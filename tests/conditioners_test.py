import contextlib

import torch
from torch import nn

from stable_audio_tools.models.conditioners import T5Conditioner


class _FakeT5(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, input_ids, attention_mask):
        self.state["autocast_entered"] = self.state.get("entered", False)
        self.state["grad_enabled"] = torch.is_grad_enabled()
        return {"last_hidden_state": torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)}


def test_t5_conditioner_enters_autocast_and_set_grad_enabled(monkeypatch):
    # `with A and B:` only enters B, so the autocast context used to be
    # constructed and discarded without ever being entered.
    state = {}

    @contextlib.contextmanager
    def recording_autocast(*args, **kwargs):
        state["entered"] = True
        yield
        state["entered"] = False

    monkeypatch.setattr(torch.amp, "autocast", recording_autocast)

    conditioner = object.__new__(T5Conditioner)
    nn.Module.__init__(conditioner)
    conditioner.enable_grad = False
    conditioner.model = _FakeT5(state)
    conditioner.proj_out = nn.Identity()
    conditioner.apply_padding = lambda embeddings, mask: embeddings

    texts = [{"input_ids": torch.zeros(3, dtype=torch.long),
              "attention_mask": torch.ones(3, dtype=torch.long)}]
    conditioner(texts, device="cpu")

    assert state["autocast_entered"] is True
    assert state["grad_enabled"] is False
