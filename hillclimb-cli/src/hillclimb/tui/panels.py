"""Portable, read-only views for a single existing run."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
import inspect
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal, Optional
from urllib.parse import urlsplit

import httpx
from prompt_toolkit import Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.styles import Style
from rich.text import Text

from ..client import HillclimbError
from ..gateway_observation import ObservationRateLimit, _is_missing_route_404
from ..observation_visuals import render_observation_lenses_panel
from ..rex.panels import observer_is_listening
from ..rex.protocol import (
    Osc7501Emitter,
    format_osc2_title,
    format_viewer_pane_label,
    write_osc_sequence,
)
from ..rex.settings import FIELD_PANELS, PANEL_FIELD_ENV, RexSettings, load_rex_settings
from ..tui_model import ConnectionState, QualifiedRunId, RunObservation, RunOrigin, RunSource
from ..tui_project import (
    render_algorithm_lines,
    render_boxes_lines,
    render_events_lines,
    render_workers_summary_lines,
)
from ..tui_sources import (
    LocalFleetDirectory, MultiSourceFleetManager, observe_run_source, source_run_reference,
)
from ..tui_synth_v1 import SynthV1Endpoint, SynthV1RunSource, is_loopback_url, resolve_auth_token
from ..terminal_appearance import ThemeMode
from ..tui_theme import (
    SCROLLBAR_STYLES,
    THEME_TOKENS,
    TerminalStyle,
    clear_terminal_title,
    rich_lines_to_ansi,
)
from .candidates import read_craftax_details, render_candidates_lines
from .evidence import (
    EvidenceTarget,
    format_evidence_citation,
    infer_evidence_summary,
    render_evidence_lines,
)
from .observation_feed import SSE_STREAM_TIMEOUT, event_reader_options, validate_observer_socket
from .presentation_model import (
    PinnedCard,
    VisualProfile,
    VisualProfilePatch,
    load_pinned_cards,
    render_pinned_cards_panel,
    resolve_visual_profile,
)
from .research import recent_trials, render_research_lines, trial_detail_lines
from .run_header import observation_status_note, render_objective_lines
from .run_preview import render_run_preview, render_run_preview_panel
from .stream_protocol import (
    CursorDisposition,
    SseFrame,
    SseFrameParser,
    SseProtocolError,
    StreamCursor,
    reconcile_run_observation,
    reduce_observation,
)

from .stream_runtime import (
    hillclimb_home_dir,
    merge_local_temper_boxes,
    read_local_sqlite_temper_boxes,
)

__all__ = [
    "PANEL_RENDERERS",
    "PanelStreamResult",
    "PanelStreamStatus",
    "merge_panel_local_boxes",
    "open_run_panel",
    "render_cards_panel",
    "render_evidence_panel",
    "render_lenses_panel",
    "render_profiled_preview_panel",
    "render_run_panel",
    "run_panel_command",
    "step_panel_sse_frame",
    "stream_panel_sse_once",
]

PanelStreamStatus = Literal["sse", "polling", "reconnecting"]


def render_cards_panel(
    observation: RunObservation,
    *,
    width: int = 100,
    cards: Sequence[PinnedCard] | None = None,
    cards_path: Path | None = None,
) -> list[Text]:
    """Render pinned worker-authored cards for `observation.summary.run_id`."""
    run_id = observation.summary.run_id
    resolved_cards = (
        tuple(card for card in cards if card.run_id == run_id)
        if cards is not None
        else load_pinned_cards(run_id=run_id, path=cards_path)
    )
    return render_pinned_cards_panel(resolved_cards, width=width, run_id=run_id)


def render_profiled_preview_panel(
    observation: RunObservation,
    *,
    width: int = 100,
    profile: VisualProfile | None = None,
    dataset: str | None = None,
    run_patch: VisualProfilePatch | None = None,
    session_patch: VisualProfilePatch | None = None,
    cards: Sequence[PinnedCard] | None = None,
    cards_path: Path | None = None,
) -> list[Text]:
    """Render a compact run preview honoring scoped `"preview"` visual profile overrides."""
    resolved = profile or resolve_visual_profile(
        "preview",
        algorithm=observation.summary.algorithm_id,
        dataset=dataset,
        run_id=observation.summary.run_id,
        run_patch=run_patch,
        session_patch=session_patch,
    )
    lines = render_run_preview(
        observation.summary,
        observation,
        width=width,
        fields=resolved.fields[:resolved.max_fields],
    )
    if resolved.show_pinned_cards:
        run_cards = (
            tuple(card for card in cards if card.run_id == observation.summary.run_id)
            if cards is not None
            else load_pinned_cards(run_id=observation.summary.run_id, path=cards_path)
        )
        if run_cards:
            lines.append(Text(""))
            lines.extend(render_pinned_cards_panel(run_cards, width=width, run_id=observation.summary.run_id))
    return lines


def render_evidence_panel(
    observation: RunObservation,
    *,
    width: int = 100,
    target: EvidenceTarget | None = None,
    log_excerpt: Sequence[str] | None = None,
    artifact_excerpt: str | None = None,
    follow_live: bool | None = None,
) -> list[Text]:
    """Render a focused evidence panel for `target` against `observation`."""
    resolved = target or EvidenceTarget(
        run_id=observation.summary.run_id,
        source_name=observation.summary.source_name,
    )
    effective_follow = resolved.follow if follow_live is None else follow_live
    return render_evidence_lines(
        observation,
        resolved,
        width=width,
        log_excerpt=log_excerpt,
        artifact_excerpt=artifact_excerpt,
        follow_live=effective_follow,
    )


def render_lenses_panel(
    observation: RunObservation,
    *,
    width: int = 100,
    dataset: str | None = None,
    now_epoch_s: float | None = None,
) -> list[Text]:
    """Render 4-tier core/algo/target/joint lenses and Canvas charts from `RunObservation`."""
    return render_observation_lenses_panel(
        observation,
        width=width,
        dataset=dataset,
        now_epoch_s=now_epoch_s,
    )


PANEL_RENDERERS: dict[str, Callable[..., list[Text]]] = {
    "events": render_events_lines,
    "workers": render_workers_summary_lines,
    "objectives": partial(render_objective_lines, full=True),
    "research": render_research_lines,
    "algorithm": render_algorithm_lines,
    "preview": render_run_preview_panel,
    "candidates": render_candidates_lines,
    "cards": render_cards_panel,
    "evidence": render_evidence_panel,
    "boxes": render_boxes_lines,
    "lenses": render_lenses_panel,
}


def merge_panel_local_boxes(
    observation: RunObservation,
    *,
    home: Path | None = None,
    include_global: bool = False,
) -> RunObservation:
    """Merge local SQLite Temper Boxes from `HILLCLIMB_HOME` onto `observation`."""
    local_boxes = read_local_sqlite_temper_boxes(
        observation.summary.run_id,
        home=home if home is not None else hillclimb_home_dir(),
        include_global=include_global,
    )
    if not local_boxes:
        return observation
    return merge_local_temper_boxes(observation, local_boxes)


def render_run_panel(
    view: str,
    observation: RunObservation,
    *,
    width: int = 100,
    evidence_target: EvidenceTarget | None = None,
    log_excerpt: Sequence[str] | None = None,
    artifact_excerpt: str | None = None,
    follow_live: bool | None = None,
    **kwargs: Any,
) -> list[Text]:
    """Render any standalone run panel view into Rich `Text` lines."""
    if view not in PANEL_RENDERERS:
        raise ValueError(f"Unknown run panel {view!r}")
    if view == "evidence":
        return render_evidence_panel(
            observation,
            width=width,
            target=evidence_target,
            log_excerpt=log_excerpt,
            artifact_excerpt=artifact_excerpt,
            follow_live=follow_live,
        )
    return PANEL_RENDERERS[view](observation, width=width, **kwargs)


@dataclass(frozen=True, slots=True)
class PanelStreamResult:
    """Outcome of a single standalone-panel SSE streaming connection attempt."""

    observation: RunObservation
    status: PanelStreamStatus
    applied_frames: int = 0
    resyncs: int = 0
    stream_ended_cleanly: bool = False
    retry_after_seconds: float | None = None
    permanent_fallback: bool = False


def step_panel_sse_frame(
    observation: RunObservation,
    cursor: StreamCursor,
    frame: SseFrame,
    *,
    run_id: str,
) -> tuple[RunObservation, CursorDisposition, bool]:
    """Advance `cursor` and fold one `SseFrame` into `observation` without I/O.

    Returns `(next_observation, disposition, needs_resync)`.
    """
    if observation.summary.run_id != run_id:
        raise ValueError("Panel observation does not belong to the selected run")
    reference = observation.summary.run_reference
    cursor.seed_observation(observation)
    disposition = cursor.observe(reference, frame, allow_sparse=observation.sparse_event_sequences)
    if disposition == "duplicate":
        return observation, disposition, False
    if disposition == "gap":
        return observation, disposition, True
    next_obs, needs_resync = reduce_observation(observation, frame)
    cursor.seed_observation(next_obs)
    return next_obs, disposition, needs_resync


async def stream_panel_sse_once(
    source: SynthV1RunSource,
    observation: RunObservation,
    cursor: StreamCursor,
    *,
    stopping: asyncio.Event,
    on_observation: Optional[Callable[[RunObservation], None]] = None,
    on_status: Optional[Callable[[PanelStreamStatus], None]] = None,
    client_factory: Optional[Callable[..., Any]] = None,
    get_observation: Optional[Callable[[], RunObservation]] = None,
) -> PanelStreamResult:
    """Run one cursor-resumed SSE session for any standalone panel, repairing gaps via snapshot."""
    run_id = source.run_id

    def _sync_latest_observation() -> None:
        nonlocal observation
        if get_observation is None:
            return
        latest = get_observation()
        if latest is observation:
            return
        reconciled_latest = reconcile_run_observation(observation, latest)
        if reconciled_latest is not None:
            observation = reconciled_latest
            cursor.seed_observation(observation)

    _sync_latest_observation()
    reference = observation.summary.run_reference
    cursor.seed_observation(observation)
    reader_options, events_path = event_reader_options(source)
    headers = {
        "Accept": "text/event-stream",
        "Last-Event-ID": cursor.last_event_id(reference),
    }
    parser = SseFrameParser()
    applied_frames = 0
    resyncs = 0
    make_client = client_factory or httpx.AsyncClient
    is_direct_upstream = getattr(source, "observer_socket", None) is None
    if is_direct_upstream:
        if source.is_route_unsupported("events_sse"):
            if on_status is not None:
                on_status("polling")
            return PanelStreamResult(
                observation=observation,
                status="polling",
                applied_frames=0,
                resyncs=0,
                stream_ended_cleanly=False,
                permanent_fallback=True,
            )
        backoff_remaining = source._rate_limit_backoff_for_endpoint().remaining_seconds()
        if backoff_remaining > 0:
            if on_status is not None:
                on_status("polling")
            return PanelStreamResult(
                observation=observation,
                status="polling",
                applied_frames=0,
                resyncs=0,
                stream_ended_cleanly=False,
                retry_after_seconds=backoff_remaining,
            )
    try:
        reader_options["headers"] = {**reader_options.get("headers", {}), **headers}
        async with make_client(**reader_options, timeout=SSE_STREAM_TIMEOUT) as reader:
            async with reader.stream("GET", events_path) as response:
                if getattr(source, "observer_socket", None) is not None and response.status_code == 409:
                    # The relay can lose the opaque resume marker when its replay buffer rolls over.
                    cursor.reset(reference, cursor.last_seq(reference))
                if getattr(response, "status_code", None) == 429:
                    err = (
                        source._rate_limit_backoff_for_endpoint().record_rate_limit(response)
                        if is_direct_upstream
                        else ObservationRateLimit(response)
                    )
                    if on_status is not None:
                        on_status("polling")
                    return PanelStreamResult(
                        observation=observation,
                        status="polling",
                        applied_frames=applied_frames,
                        resyncs=resyncs,
                        stream_ended_cleanly=False,
                        retry_after_seconds=err.retry_after_seconds,
                    )
                if getattr(response, "status_code", None) == 404 and is_direct_upstream:
                    if hasattr(response, "aread"):
                        await response.aread()
                    if _is_missing_route_404(response):
                        source.mark_route_unsupported("events_sse")
                        if on_status is not None:
                            on_status("polling")
                        return PanelStreamResult(
                            observation=observation,
                            status="polling",
                            applied_frames=applied_frames,
                            resyncs=resyncs,
                            stream_ended_cleanly=False,
                            permanent_fallback=True,
                        )
                response.raise_for_status()
                raw_headers = getattr(response, "headers", None)
                content_type = (raw_headers.get("content-type", "") if raw_headers is not None else "").strip().lower()
                if content_type and "text/event-stream" not in content_type:
                    raise SseProtocolError(
                        f"Gateway event stream returned non-SSE content-type {content_type!r}"
                    )
                if on_status is not None:
                    on_status("sse")
                async for line in response.aiter_lines():
                    if stopping.is_set():
                        _sync_latest_observation()
                        return PanelStreamResult(
                            observation=observation,
                            status="sse",
                            applied_frames=applied_frames,
                            resyncs=resyncs,
                            stream_ended_cleanly=True,
                        )
                    frame = parser.feed_line(line)
                    if frame is None:
                        continue
                    _sync_latest_observation()
                    observation, disposition, needs_resync = step_panel_sse_frame(
                        observation, cursor, frame, run_id=run_id
                    )
                    if disposition == "apply":
                        applied_frames += 1
                        if on_observation is not None:
                            on_observation(observation)
                    if needs_resync:
                        resyncs += 1
                        try:
                            repaired = await asyncio.to_thread(observe_run_source, source)
                        except (HillclimbError, OSError, ValueError):
                            _sync_latest_observation()
                            if on_status is not None:
                                on_status("reconnecting")
                            return PanelStreamResult(
                                observation=observation,
                                status="reconnecting",
                                applied_frames=applied_frames,
                                resyncs=resyncs,
                                stream_ended_cleanly=False,
                            )
                        _sync_latest_observation()
                        reconciled = reconcile_run_observation(
                            observation, repaired, source="reconnect"
                        )
                        if reconciled is not None:
                            observation = reconciled
                            cursor.seed_observation(observation)
                            if on_observation is not None:
                                on_observation(observation)
                        if disposition == "gap":
                            return PanelStreamResult(
                                observation=observation,
                                status="reconnecting",
                                applied_frames=applied_frames,
                                resyncs=resyncs,
                                stream_ended_cleanly=False,
                            )
                    if observation.summary.state.is_terminal:
                        return PanelStreamResult(
                            observation=observation,
                            status="sse",
                            applied_frames=applied_frames,
                            resyncs=resyncs,
                            stream_ended_cleanly=True,
                        )
    except (httpx.HTTPError, SseProtocolError, ValueError, OSError) as exc:
        _sync_latest_observation()
        if on_status is not None:
            on_status("polling")
        retry_after = None
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
            err = (
                source._rate_limit_backoff_for_endpoint().record_rate_limit(exc.response)
                if is_direct_upstream
                else ObservationRateLimit(exc.response)
            )
            retry_after = err.retry_after_seconds
        return PanelStreamResult(
            observation=observation,
            status="polling",
            applied_frames=applied_frames,
            resyncs=resyncs,
            stream_ended_cleanly=False,
            retry_after_seconds=retry_after,
        )
    _sync_latest_observation()
    return PanelStreamResult(
        observation=observation,
        status="reconnecting",
        applied_frames=applied_frames,
        resyncs=resyncs,
        stream_ended_cleanly=True,
    )


def _load_evidence_excerpts(
    source: RunSource,
    observation: RunObservation,
    target: EvidenceTarget,
) -> tuple[tuple[str, ...] | None, str | None]:
    """Best-effort bounded log and artifact excerpts for standalone evidence views."""
    log_excerpt: tuple[str, ...] | None = None
    artifact_excerpt: str | None = None

    if target.stream is not None or target.worker_id is not None:
        try:
            from .run_log_tools import call_run_log_tool

            args: dict[str, Any] = {"limit": 20, "tail": bool(target.follow)}
            if target.stream is not None:
                args["streams"] = [target.stream]
            if target.worker_id is not None:
                args["slot"] = target.worker_id
            doc = call_run_log_tool("search_run_logs", args, source)
            hits = doc.get("hits") if isinstance(doc, dict) else None
            if isinstance(hits, list) and hits:
                formatted: list[str] = []
                for item in hits[:20]:
                    if not isinstance(item, dict):
                        continue
                    stream_id = str(item.get("stream") or target.stream or "")
                    text = str(item.get("snippet") or item.get("text") or item.get("summary") or "").strip()
                    if text:
                        formatted.append(f"[{stream_id}] {text}" if stream_id else text)
                if formatted:
                    log_excerpt = tuple(formatted)
        except (HillclimbError, OSError, ValueError, RuntimeError):
            pass

    if target.artifact_name is not None:
        artifact = next(
            (a for a in observation.outputs if a.name == target.artifact_name or a.path_or_id == target.artifact_name),
            None,
        )
        if artifact is not None:
            try:
                artifact_excerpt = source.read_output(artifact, max_bytes=4096)
            except (HillclimbError, OSError, ValueError):
                pass

    return log_excerpt, artifact_excerpt


def run_panel_command(
    view: str, source: RunSource, *, cwd: Path, runs_root: Path | None, auth_token_env: str,
    worker_fields: tuple[str, ...] | None = None,
    fields: tuple[str, ...] | None = None,
    theme: ThemeMode = "auto",
    evidence_target: EvidenceTarget | None = None,
) -> tuple[list[str], str] | None:
    """Build argv and a deduplication key for opening a viewer in another terminal."""
    command = [
        sys.executable, "-m", "hillclimb.cli", "tui",
        "--panel", view, "--run-id", source.run_id,
    ]
    if view == "evidence" and evidence_target is not None:
        command.extend(evidence_target.cli_args())
    if theme != "auto":
        command.extend(["--theme", theme])
    observer_socket = getattr(source, "observer_socket", None)
    if observer_socket is not None:
        command.extend(["--observer-socket", str(observer_socket)])
    environment = PANEL_FIELD_ENV.get(view)
    if view == "workers":
        selected = fields if fields is not None else worker_fields
        if selected is not None:
            command.extend(["--worker-fields", ",".join(selected)])
    elif environment is not None:
        field_list = ",".join(fields) if fields is not None else os.getenv(environment)
        if field_list is not None:
            command[:0] = ["/usr/bin/env", f"{environment}={field_list}"]
    profile = getattr(source, "source_profile", None)
    config_path = getattr(source, "source_config_path", None)
    if profile is not None:
        if config_path is None:
            return None
        config_path = Path(config_path).expanduser().resolve()
        command.extend(["--sources-config", str(config_path), "--source", profile.name])
        disk_root = (runs_root or cwd / ".hillclimb" / "runs").resolve()
        if runs_root is not None:
            command.extend(["--runs-dir", str(disk_root)])
        source_key = f"{config_path}:{profile.name}:{profile.endpoint or disk_root}"
        if profile.account_scope:
            source_key += f":account={profile.account_scope}"
        return command, source_key
    if isinstance(source, SynthV1RunSource):
        endpoint = source.endpoint.url
        parsed = urlsplit(endpoint)
        if parsed.username is not None or parsed.query or parsed.fragment:
            return None
        effective_auth_env = auth_token_env
        source_auth_env = getattr(source, "auth_token_env", None) or getattr(source.endpoint, "auth_token_env", None)
        if isinstance(source_auth_env, str) and source_auth_env.strip() and auth_token_env == "SYNTH_API_KEY":
            effective_auth_env = source_auth_env.strip()
        endpoint_flag = "--cloud-url" if source.origin is RunOrigin.CLOUD_SWARMS else "--url"
        command.extend([endpoint_flag, endpoint, "--auth-token-env", effective_auth_env])
        return command, endpoint
    root = (runs_root or cwd / ".hillclimb" / "runs").resolve()
    command.extend(["--runs-dir", str(root)])
    return command, str(root)


def open_run_panel(
    view: str,
    run_id: str,
    *,
    url: str | None,
    cloud_url: str | None,
    auth_token_env: str,
    runs_root: Path | None,
    plain: bool = False,
    worker_fields: str | None = None,
    theme: ThemeMode = "auto",
    run_plan: Path | None = None,
    replay_summary: Path | None = None,
    swarm_evidence: Path | None = None,
    sources_config: Path | None = None,
    source_name: str | None = None,
    observer_socket: Path | None = None,
    evidence_target: EvidenceTarget | None = None,
) -> None:
    """Show the same panel in a Rex split or in a standalone terminal."""
    if view not in PANEL_RENDERERS:
        raise ValueError(f"Unknown run panel {view!r}")
    if url and cloud_url:
        raise ValueError("Select one endpoint when opening a run panel")
    if observer_socket is not None:
        observer_socket = validate_observer_socket(observer_socket)
    endpoint_url = cloud_url or url
    if source_name is not None or sources_config is not None or ":" in run_id:
        if endpoint_url:
            raise ValueError("Select a named source or an explicit endpoint")
        if source_name is None:
            reference = QualifiedRunId.parse(run_id)
        else:
            reference = QualifiedRunId(source_name, run_id)
        fleet = MultiSourceFleetManager.from_config(
            config_path=sources_config, runs_root=runs_root,
            credential_resolver=(lambda _profile: None) if observer_socket is not None else None,
        )
        source = fleet.open_qualified_run(reference)
        run_id = reference.run_id
    elif endpoint_url:
        origin = (
            RunOrigin.CLOUD_SWARMS if cloud_url or not is_loopback_url(endpoint_url)
            else RunOrigin.LOCAL_AR_BRIDGE
        )
        endpoint = SynthV1Endpoint(
            url=endpoint_url,
            origin=origin,
            auth_token=resolve_auth_token(endpoint_url, auth_token_env=auth_token_env) if observer_socket is None else None,
        )
        source: RunSource = SynthV1RunSource(endpoint, run_id)
    else:
        fleet = LocalFleetDirectory(runs_root=runs_root)
        summary = next((item for item in fleet.list_fleet().runs if item.run_id == run_id), None)
        if summary is None:
            raise HillclimbError(f"Run {run_id} was not found in the local fleet")
        source = fleet.open_source(summary)

    render = PANEL_RENDERERS[view]
    if view in FIELD_PANELS:
        try:
            panel_settings = load_rex_settings((view,))
        except (OSError, ValueError):
            panel_settings = RexSettings()
        fields = panel_settings.selected_fields(view)
        if view == "workers" and worker_fields is not None:
            fields = tuple(filter(None, worker_fields.split(",")))
        if fields is not None:
            if view == "workers":
                render = partial(render_workers_summary_lines, worker_fields=",".join(fields))
            elif view == "algorithm":
                render = partial(render_algorithm_lines, evidence_fields=fields)
            else:
                render = partial(render_run_preview_panel, fields=fields)
    with closing(source):
        if observer_socket is not None:
            if not isinstance(source, SynthV1RunSource):
                raise ValueError("Shared observation requires a Swarms gateway run")
            source.observer_socket = observer_socket
        if view in {"preview", "boxes"}:
            base_box_render = render
            home_dir = hillclimb_home_dir()
            local_boxes: tuple[Any, ...] = ()
            last_read = float("-inf")

            def render(obs: RunObservation, **kwargs: Any) -> list[Text]:
                nonlocal local_boxes, last_read
                now = time.monotonic()
                if now - last_read >= 2.0:
                    local_boxes = read_local_sqlite_temper_boxes(
                        obs.summary.run_id,
                        home=home_dir,
                        include_global=(view == "boxes"),
                    )
                    last_read = now
                merged_obs = merge_local_temper_boxes(obs, local_boxes) if local_boxes else obs
                return base_box_render(merged_obs, **kwargs)

        observation = observe_run_source(source)
        if run_plan is not None:
            if source.origin in {RunOrigin.CLOUD_SWARMS, RunOrigin.SELF_HOSTED} or run_plan.parent.name != run_id:
                raise ValueError("--run-plan must belong to the selected local run")
            plan = json.loads(run_plan.read_text(encoding="utf-8"))
            if not isinstance(plan, dict) or plan.get("algorithm") != observation.summary.algorithm_id:
                raise ValueError("--run-plan algorithm does not match the selected run")
            panel_render = render

            def render(obs: RunObservation, **kwargs) -> list[Text]:
                summary = obs.summary
                version = plan.get("algorithm_version")
                topology = plan.get("topology_spec_id")
                return panel_render(replace(obs, summary=replace(
                    summary,
                    algorithm_version=summary.algorithm_version or (version if isinstance(version, str) else None),
                    topology_spec_id=summary.topology_spec_id or (topology if isinstance(topology, str) else None),
                )), **kwargs)

        replay_dir = None
        if replay_summary is not None:
            path = replay_summary.resolve()
            replay_dir = next((parent for parent in path.parents if parent.name == run_id), None)
            if source.origin in {RunOrigin.CLOUD_SWARMS, RunOrigin.SELF_HOSTED} or replay_dir is None:
                raise ValueError("--replay-summary must belong to the selected local run")
            with path.open("rb") as stream:
                report = json.loads(stream.read(262145))
            score = report.get("score") if isinstance(report, dict) else None
            if (
                type(score) not in (int, float) or not 0 <= score <= 1
                or report.get("schema") != "cybernetics-rs.craftax-classic-rust-policy.summary.v1"
                or type(report.get("episodes")) is not int or report["episodes"] < 1
            ):
                raise ValueError("--replay-summary must contain a scored Craftax evaluation")
            base_render = render
            label = f"Offline sealed replay {score:.4f} · {report['episodes']} episodes"

            def render(obs: RunObservation, **kwargs) -> list[Text]:
                lines = base_render(obs, **kwargs)
                row = Text(label, style="bold")
                row.truncate(kwargs.get("width", 100), overflow="ellipsis")
                lines.insert(min(2, len(lines)) if view == "preview" else 0, row)
                return lines

        if swarm_evidence is not None:
            from .swarm_panels import load_swarm_evidence, with_swarm_evidence

            recovered_findings = load_swarm_evidence(swarm_evidence, run_id)
            swarm_render = render

            def render(obs: RunObservation, **kwargs: Any) -> list[Text]:
                return swarm_render(with_swarm_evidence(obs, recovered_findings), **kwargs)

        resolved_evidence = evidence_target
        log_excerpt: tuple[str, ...] | None = None
        artifact_excerpt: str | None = None
        if view == "evidence":
            if resolved_evidence is None:
                resolved_evidence = EvidenceTarget(
                    run_id=observation.summary.run_id,
                    source_name=observation.summary.source_name,
                )
            log_excerpt, artifact_excerpt = _load_evidence_excerpts(source, observation, resolved_evidence)

        if plain or not sys.stdin.isatty() or not sys.stdout.isatty():
            if view == "candidates":
                kwargs: dict[str, Any] = {
                    "details": read_craftax_details(
                        observation, run_directory=replay_dir, read_output=source.read_output,
                    )
                }
            elif view == "evidence":
                kwargs = {
                    "target": resolved_evidence,
                    "log_excerpt": log_excerpt,
                    "artifact_excerpt": artifact_excerpt,
                    "follow_live": bool(resolved_evidence.follow) if resolved_evidence is not None else False,
                }
            elif view in {"workers", "algorithm", "boxes"} and _accepts_now_epoch_s(render):
                kwargs = {"now_epoch_s": time.time()}
            else:
                kwargs = {}
            print("\n".join(line.plain for line in render(observation, **kwargs)))
            return
        asyncio.run(
            _watch_panel(
                source,
                view,
                observation,
                render,
                candidate_directory=replay_dir,
                theme=theme,
                evidence_target=resolved_evidence,
                log_excerpt=log_excerpt,
                artifact_excerpt=artifact_excerpt,
            )
        )


def _accepts_now_epoch_s(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "now_epoch_s" in sig.parameters or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


async def _watch_panel(
    source: RunSource,
    view: str,
    observation: RunObservation,
    render: Callable[..., list[Text]],
    *,
    candidate_directory: Path | None = None,
    theme: ThemeMode = "auto",
    output: Any = None,
    evidence_target: EvidenceTarget | None = None,
    log_excerpt: Sequence[str] | None = None,
    artifact_excerpt: str | None = None,
    on_cite: Callable[[str], None] | None = None,
    clock_interval_seconds: float = 1.0,
) -> None:
    import base64

    row = 0
    line_count = 1
    stream_status: PanelStreamStatus = "sse" if isinstance(source, SynthV1RunSource) else "polling"
    keys = KeyBindings()
    stopping = asyncio.Event()
    showing_objectives = False
    research_evidence: list[Text] | None = None
    selected_trial: str | None = None
    candidate_details = None
    osc7501 = Osc7501Emitter(is_operator_pane=False)
    profile = getattr(source, "source_profile", None)
    viewer_source_name = profile.name if profile is not None else None
    last_title: str | None = None
    follow_live = bool(evidence_target.follow) if evidence_target is not None else False
    emitted_citations: list[str] = []
    cite_banner: str = ""

    def active_view() -> str:
        return "objectives" if showing_objectives else view

    def sync_title() -> None:
        nonlocal last_title
        next_title = format_viewer_pane_label(
            active_view(),
            source.run_id,
            source_name=viewer_source_name,
        )
        if next_title != last_title:
            set_fn = getattr(app.output, "set_title", None)
            if callable(set_fn):
                set_fn(next_title)
            write_osc_sequence(app.output, format_osc2_title(next_title))
            last_title = next_title
        write_osc_sequence(app.output, osc7501.emit_identity(run_id=source.run_id))

    def panel_text():
        nonlocal line_count, row
        width = max(1, app.output.get_size().columns - 2)
        display_obs = (
            replace(
                observation,
                connection_state=ConnectionState.RECONNECTING,
                connection_detail="Stream reconnecting",
            )
            if stream_status == "reconnecting"
            and observation.connection_state is ConnectionState.CONNECTED
            else observation
        )
        if research_evidence is not None:
            lines = research_evidence
        elif selected_trial and (trial := display_obs.research.get("trials", {}).get(selected_trial)):
            lines = [Text("t next trial · e report · Esc overview · q close", "dim"), *trial_detail_lines(display_obs.research, trial)]
        elif showing_objectives:
            lines = render_objective_lines(display_obs, width, full=True)
        elif view == "evidence":
            target = evidence_target or EvidenceTarget(
                run_id=display_obs.summary.run_id,
                source_name=display_obs.summary.source_name,
            )
            lines = render(
                display_obs,
                width=width,
                target=target,
                log_excerpt=log_excerpt,
                artifact_excerpt=artifact_excerpt,
                follow_live=follow_live,
            )
            if cite_banner:
                banner = Text(f"  Cited   {cite_banner}", style="bold green")
                banner.truncate(width, overflow="ellipsis")
                lines.append(banner)
        else:
            kwargs: dict[str, Any] = {"details": candidate_details} if view == "candidates" else {}
            if view in {"workers", "algorithm", "boxes"} and _accepts_now_epoch_s(render):
                kwargs["now_epoch_s"] = time.time()
            lines = render(display_obs, width=width, **kwargs)
        line_count = max(1, len(lines))
        row = min(row, line_count - 1)
        return rich_lines_to_ansi(lines, width=width, bg=None)

    @keys.add("q")
    @keys.add("c-c")
    def close_panel(event) -> None:
        event.app.exit()

    if view == "research":
        @keys.add("escape")
        def show_research_overview(event) -> None:
            nonlocal research_evidence, selected_trial, row
            research_evidence = None
            selected_trial = None
            row = 0

        @keys.add("t")
        def next_trial(event) -> None:
            nonlocal research_evidence, selected_trial, row
            choices = [trial["id"] for trial in recent_trials(observation.research)] + [None]
            index = choices.index(selected_trial) if selected_trial in choices else -1
            selected_trial = choices[(index + 1) % len(choices)]
            research_evidence = None
            row = 0

        @keys.add("e")
        def toggle_research_evidence(event) -> None:
            nonlocal research_evidence, row
            if research_evidence is not None:
                research_evidence = None
                row = 0
                return
            from hashlib import sha256

            from ..tui_model import OutputArtifact

            points = tuple(
                item for item in observation.research.get("measurements", ())
                if isinstance(item, dict) and item.get("authority") == "evaluator"
                and isinstance(item.get("output_id"), str)
            )
            selected = observation.research.get("trials", {}).get(selected_trial)
            point = selected or (points[-1] if points else {})
            output_id = point.get("output_id")
            if not output_id:
                research_evidence = [Text("Awaiting a published report · e to return")]
                return
            report_title = "Public worker report" if selected else "Public evaluator report"
            metrics = selected.get("metrics", {}).items() if selected else (
                (measurement["objective_id"], measurement)
                for measurement in points if measurement["output_id"] == output_id
            )
            loading = [Text(f"Loading {report_title.lower()} · e to return", "dim")]
            research_evidence = loading
            row = 0

            async def read_report() -> None:
                nonlocal research_evidence, row
                artifact = OutputArtifact(report_title, "application/json", path_or_id=output_id)
                lines = [
                    Text(f"{report_title} · e to return", "bold cyan"),
                    Text(f"Output {output_id}"),
                    Text(f"Policy {point['policy_sha256']}"),
                    Text(f"Evaluation {point['evaluation_id']}"),
                ]
                try:
                    content = await asyncio.to_thread(source.read_output, artifact, max_bytes=262144)
                    digest = point.get("evidence_sha256")
                    if digest and sha256(content.encode("utf-8")).hexdigest() != digest:
                        raise ValueError("Report digest mismatch")
                    data = json.loads(content)
                except (HillclimbError, OSError, ValueError):
                    lines.append(Text("Report could not be read", "dim"))
                else:
                    if isinstance(data, dict):
                        lines.append(Text(f"Episodes {data.get('episodes', '—')} · score {data.get('score', '—')}"))
                        lines.append(Text())
                    for objective_id, measurement in metrics:
                        lines.append(Text(
                            f"{objective_id} · {measurement['numerator']}/{measurement['denominator']}"
                        ))
                if research_evidence is not loading:
                    return
                research_evidence = lines
                row = 0
                event.app.invalidate()

            event.app.create_background_task(read_report())

    if view == "preview":
        @keys.add("o")
        def toggle_objectives(event) -> None:
            nonlocal showing_objectives, row
            showing_objectives = not showing_objectives
            row = 0
            sync_title()
            event.app.invalidate()

    if view == "evidence":
        @keys.add("f")
        def toggle_follow(event) -> None:
            nonlocal follow_live, row
            follow_live = not follow_live
            row = 0
            sync_title()
            event.app.invalidate()

        @keys.add("c")
        def cite_evidence(event) -> None:
            nonlocal cite_banner
            target = evidence_target or EvidenceTarget(
                run_id=observation.summary.run_id,
                source_name=observation.summary.source_name,
            )
            draft = format_evidence_citation(target, summary=infer_evidence_summary(observation, target))
            emitted_citations.append(draft)
            cite_banner = draft
            if on_cite is not None:
                on_cite(draft)
            else:
                try:
                    encoded = base64.b64encode(draft.encode("utf-8")).decode("ascii")
                    app.output.write_raw(f"\x1b]52;c;{encoded}\x07")
                    app.output.flush()
                except Exception:
                    pass
            event.app.invalidate()

    @keys.add("up")
    @keys.add("k")
    @keys.add("down")
    @keys.add("j")
    @keys.add("pageup")
    @keys.add("pagedown")
    def scroll(event) -> None:
        nonlocal row
        key = event.key_sequence[-1].key
        page = max(1, app.output.get_size().rows - 3)
        delta = {
            "up": -1, "k": -1, "down": 1, "j": 1,
            "pageup": -page, "pagedown": page,
        }[key]
        row = max(0, min(line_count - 1, row + delta))

    content = Window(
        FormattedTextControl(panel_text, focusable=True, get_cursor_position=lambda: Point(x=0, y=row)),
        right_margins=[ScrollbarMargin()],
        wrap_lines=False,
        always_hide_cursor=True,
    )

    def header_tokens() -> list[tuple[str, str]]:
        status_note = ""
        if observation.connection_state is not ConnectionState.CONNECTED:
            if active_view() in {"algorithm", "workers", "preview"}:
                status_note = " · disconnected"
            else:
                status_note = f" · {observation_status_note(observation)}"
        elif stream_status == "reconnecting":
            status_note = " · reconnecting"
        elif stream_status == "polling" and isinstance(source, SynthV1RunSource):
            status_note = " · polling"
        identity = "" if active_view() == "preview" else f" · {source_run_reference(source)}"
        mode_hint = ""
        if view == "preview":
            mode_hint = " · o preview" if showing_objectives else " · o objectives"
        elif view == "research":
            mode_hint = " · t trials · e report"
        elif view == "evidence":
            mode_hint = (" · f pin" if follow_live else " · f follow live") + " · c cite"
        return [
            ("class:header", f" {active_view().title()}{identity}"),
            ("class:conn-warn" if status_note else "class:header", status_note),
            ("class:dim", mode_hint),
            ("class:dim", " · q close"),
        ]

    header = Window(
        FormattedTextControl(header_tokens),
        height=1,
        style="class:header",
    )
    canvas = "" if theme == "auto" else f"fg:{THEME_TOKENS.fg_primary} bg:{THEME_TOKENS.bg_canvas}"
    terminal_style = TerminalStyle(theme)
    app: Application[None] = Application(
        layout=Layout(HSplit([header, content]), focused_element=content),
        key_bindings=keys,
        style=Style.from_dict({
            **SCROLLBAR_STYLES,
            "": canvas, "header": "bold", "dim": "", "conn-warn": "ansiyellow bold",
        }),
        style_transformation=terminal_style,
        color_depth=ColorDepth.from_env() or ColorDepth.TRUE_COLOR,
        full_screen=True,
        **({"output": output} if output is not None else {}),
    )

    cursor = StreamCursor()
    cursor.seed_observation(observation)

    async def refresh() -> None:
        nonlocal observation, candidate_details, log_excerpt, artifact_excerpt
        while not stopping.is_set():
            relay = getattr(source, "observer_socket", None)
            if relay is not None and not relay.exists():
                app.exit()
                return
            if view == "candidates":
                candidate_details = await asyncio.to_thread(
                    read_craftax_details, observation, candidate_details,
                    run_directory=candidate_directory, read_output=source.read_output,
                )
                app.invalidate()
            elif view == "evidence" and follow_live:
                live_target = evidence_target or EvidenceTarget(
                    run_id=observation.summary.run_id,
                    source_name=observation.summary.source_name,
                    follow=True,
                )
                if not live_target.follow:
                    live_target = replace(live_target, follow=True)
                log_excerpt, artifact_excerpt = await asyncio.to_thread(
                    _load_evidence_excerpts, source, observation, live_target
                )
                app.invalidate()
            try:
                await asyncio.wait_for(stopping.wait(), timeout=3)
                return
            except TimeoutError:
                pass
            try:
                updated = await asyncio.to_thread(observe_run_source, source)
            except (HillclimbError, OSError, ValueError) as error:
                if relay is not None and not await asyncio.to_thread(observer_is_listening, str(relay)):
                    app.exit()
                    return
                observation = replace(observation, connection_state=ConnectionState.DEGRADED, connection_detail=str(error))
            else:
                reconciled = reconcile_run_observation(observation, updated, source="poll")
                if reconciled is not None:
                    observation = reconciled
                    cursor.seed_observation(observation)
            app.invalidate()

    async def follow_stream(stream_source: SynthV1RunSource) -> None:
        nonlocal observation, stream_status

        def _on_obs(updated: RunObservation) -> None:
            nonlocal observation
            reconciled = reconcile_run_observation(observation, updated, source="sse")
            if reconciled is not None:
                observation = reconciled
                app.invalidate()

        def _on_status(next_status: PanelStreamStatus) -> None:
            nonlocal stream_status
            if stream_status != next_status:
                stream_status = next_status
                app.invalidate()

        backoff_seconds = 1.0
        while not stopping.is_set() and not observation.summary.state.is_terminal:
            result = await stream_panel_sse_once(
                stream_source,
                observation,
                cursor,
                stopping=stopping,
                on_observation=_on_obs,
                on_status=_on_status,
                get_observation=lambda: observation,
            )
            stream_status = result.status
            app.invalidate()
            if result.permanent_fallback or stopping.is_set() or observation.summary.state.is_terminal:
                return
            if result.applied_frames > 0:
                backoff_seconds = 1.0
            wait_seconds = result.retry_after_seconds if result.retry_after_seconds is not None else backoff_seconds
            if result.applied_frames == 0:
                backoff_seconds = min(15.0, backoff_seconds * 2.0)
            try:
                await asyncio.wait_for(stopping.wait(), timeout=wait_seconds)
                return
            except TimeoutError:
                pass

    async def tick_clock() -> None:
        while not stopping.is_set() and not observation.summary.state.is_terminal:
            try:
                await asyncio.wait_for(stopping.wait(), timeout=clock_interval_seconds)
                return
            except TimeoutError:
                pass
            if stopping.is_set() or observation.summary.state.is_terminal:
                return
            app.invalidate()

    sync_title()
    task = asyncio.create_task(refresh())
    clock_task = asyncio.create_task(tick_clock())
    streaming = profile is None or profile.capabilities.streaming
    stream = (
        asyncio.create_task(follow_stream(source))
        if isinstance(source, SynthV1RunSource) and streaming
        else None
    )
    try:
        async with terminal_style.follow(app):
            await app.run_async()
    finally:
        stopping.set()
        bg_tasks: list[asyncio.Task[Any]] = [task, clock_task]
        if stream is not None:
            bg_tasks.append(stream)
        for bg in bg_tasks:
            if not bg.done():
                bg.cancel()
        await asyncio.gather(*bg_tasks, return_exceptions=True)
        write_osc_sequence(app.output, osc7501.clear_sequence())
        clear_terminal_title(app.output)
    if emitted_citations and on_cite is None:
        print(emitted_citations[-1])
