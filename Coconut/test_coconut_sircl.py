from pathlib import Path
from types import SimpleNamespace
import copy
import sys

import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parent))

from coconut import Coconut  # noqa: E402
from trajectory_consistency import TrajectoryConsistencyLoss  # noqa: E402


class TinyCachedLM(nn.Module):
    def __init__(self, vocab_size=32, hidden_size=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.hidden = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embedding

    def forward(
        self,
        inputs_embeds,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        output_hidden_states=False,
        **kwargs,
    ):
        hidden = torch.tanh(self.hidden(inputs_embeds))
        logits = self.lm_head(hidden)
        return SimpleNamespace(
            logits=logits,
            hidden_states=(hidden,),
            past_key_values=object(),
        )


def make_batch(variable_latents=False):
    latent_id = 3
    first = [5, 6, latent_id, latent_id, 7, 8, 2]
    second = [9, 10, latent_id, 4 if variable_latents else latent_id, 7, 11, 2]
    input_ids = torch.tensor([first, second])
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(input_ids.shape[1]).repeat(input_ids.shape[0], 1)
    labels = input_ids.clone()
    return input_ids, attention_mask, labels, position_ids


def make_model(base, enabled=False, factor=0.0, radius=0.01):
    config = SimpleNamespace(
        use_trajectory_consistency=enabled,
        trajectory_loss_factor=factor,
        trajectory_radius_threshold=radius,
    )
    return Coconut(
        base,
        latent_token_id=3,
        start_latent_id=6,
        end_latent_id=7,
        eos_token_id=2,
        configs=config,
    )


def test_lambda_zero_matches_disabled_path():
    torch.manual_seed(7)
    base = TinyCachedLM()
    disabled = make_model(copy.deepcopy(base), enabled=False)
    zero_weight = make_model(copy.deepcopy(base), enabled=True, factor=0.0)
    batch = make_batch()

    disabled_output = disabled(*batch)
    zero_output = zero_weight(*batch)

    torch.testing.assert_close(disabled_output.logits, zero_output.logits)
    torch.testing.assert_close(disabled_output.task_loss, zero_output.task_loss)
    torch.testing.assert_close(disabled_output.loss, zero_output.loss)
    assert disabled_output.trajectory_loss is None
    assert zero_output.trajectory_loss is not None
    assert zero_output.latent_embeddings.shape == (2, 2, 8)
    assert zero_output.latent_mask.all()


def test_sircl_loss_is_added_and_backpropagates():
    torch.manual_seed(11)
    model = make_model(TinyCachedLM(), enabled=True, factor=0.25, radius=0.0)
    output = model(*make_batch())

    torch.testing.assert_close(
        output.loss,
        output.task_loss + 0.25 * output.trajectory_loss,
    )
    assert output.trajectory_loss.item() > 0
    output.loss.backward()
    assert model.base_causallm.hidden.weight.grad is not None
    assert model.base_causallm.hidden.weight.grad.abs().sum().item() > 0
    assert output.trajectory_stats["violation_rate"].item() > 0


def test_variable_latent_counts_use_mask():
    torch.manual_seed(13)
    model = make_model(TinyCachedLM(), enabled=True, factor=0.1, radius=0.0)
    output = model(*make_batch(variable_latents=True))

    assert output.latent_mask.tolist() == [[True, True], [True, False]]
    manual = TrajectoryConsistencyLoss(radius_threshold=0.0)(
        output.latent_embeddings,
        output.latent_mask,
    )
    torch.testing.assert_close(output.trajectory_loss, manual)
    assert output.trajectory_stats["valid_count"].item() == 3


def test_generate_can_return_exact_latent_trajectory():
    torch.manual_seed(17)
    model = make_model(TinyCachedLM(), enabled=False)
    input_ids, attention_mask, _, _ = make_batch()

    tokens, trajectory, mask = model.generate(
        input_ids=input_ids[:1],
        attention_mask=attention_mask[:1],
        max_new_tokens=1,
        output_trajectory=True,
    )

    assert tokens.shape[0] == 1
    assert trajectory.shape == (2, 1, 8)
    assert mask.tolist() == [[True], [True]]
