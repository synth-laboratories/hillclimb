"""Validate pending guidance before delivering it to the research inbox."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .wire import validate_wire_id

__all__ = ["PendingResearchMessage", "ResearchDeliveryError", "ResearchInboxMessage"]


class ResearchDeliveryError(ValueError):
    """A retained research message lacks evidence for delivery."""


@dataclass(frozen=True, slots=True)
class ResearchInboxMessage:
    board_id: str
    text: str
    recipient: str
    sender: str


@dataclass(frozen=True, slots=True)
class PendingResearchMessage:
    run_id: str
    message_id: str
    author: str
    kind: str
    body_json: str

    def inbox_message(self) -> ResearchInboxMessage:
        """Read one message body while keeping its run and delivery IDs authoritative."""
        try:
            validate_wire_id(self.message_id, "msg")
            body = json.loads(self.body_json)
        except (ValueError, RecursionError) as error:
            raise ResearchDeliveryError(f"Unreadable research message {self.message_id}") from error
        if not isinstance(body, dict) or body.get("kind") != "available":
            raise ResearchDeliveryError(f"Research message {self.message_id} lacks an available body")
        text, recipient = body.get("text"), body.get("recipient")
        if not isinstance(text, str) or not text.strip() or "\0" in text or len(text) > 8192:
            raise ResearchDeliveryError(f"Invalid text in research message {self.message_id}")
        if not isinstance(recipient, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}", recipient):
            raise ResearchDeliveryError(f"Invalid recipient for research message {self.message_id}")
        if self.author == "customer" and self.kind in {"guidance", "directive"}:
            return ResearchInboxMessage(self.message_id, text, recipient, "operator")
        firing_id = body.get("firing_id")
        if self.author == "temper_box" and self.kind == "directive" and isinstance(firing_id, str):
            if re.fullmatch(r"fir_[0-9a-f]{22}", firing_id):
                return ResearchInboxMessage(f"temper:{firing_id}", text, recipient, "temper_box")
        raise ResearchDeliveryError(f"Invalid author or wake identity for research message {self.message_id}")
