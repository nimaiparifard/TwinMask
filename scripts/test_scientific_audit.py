import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.research_twinmask_v6 import training_edge_loss
from scripts.scientific_v6 import degree_shuffle
from twinmask.data import sample_negatives
from twinmask.model import ABSENT
from twinmask.sampler import SubgraphSampler
from twinmask import tm
from twinmask.tm import corrupt


class ScientificAuditTests(unittest.TestCase):
    def test_phase1_records_nonfinite_gradient_and_batch(self):
        from types import SimpleNamespace

        model = torch.nn.Linear(1, 1, bias=False)
        model.lm = SimpleNamespace(config=SimpleNamespace(vocab_size=10))
        model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        data = dict(num_nodes=4, train_pos=torch.tensor([[0], [1]]),
                    val_pos=torch.tensor([[0], [2]]), val_neg=torch.tensor([[0], [3]]),
                    val_mask=torch.zeros(4, dtype=torch.bool), cold_nodes=torch.empty(0, dtype=torch.long),
                    tokens=torch.tensor([[0, 24, 2, 1]]*4))
        losses = model.weight.sum(), torch.zeros(())
        with TemporaryDirectory() as folder, patch.object(tm, "DEV", "cpu"), \
                patch.object(tm, "TwinMask", return_value=model), \
                patch.object(tm, "forward_losses", return_value=losses):
            with self.assertRaisesRegex(FloatingPointError, "at update 1"):
                tm.train("toy", steps=1, bs=1, k=2, data=data, tiny=True,
                         checkpoint_dir=folder, failure_dir=folder)
            report = json.loads((Path(folder) / "failure_report.json").read_text())
            self.assertEqual(report["first_nonfinite_gradient_parameter"], "weight")
            snapshot = torch.load(Path(folder) / "failure_batch.pt", weights_only=True)
            self.assertEqual(tuple(snapshot["batch"]["ids"].shape), (1, 2, 4))

    def test_training_negatives_exclude_all_reserved_pairs(self):
        allowed = np.arange(5)
        forbidden = {1, 2, 3, 4, 7, 8, 9}
        sampled = sample_negatives(5, 3, forbidden, np.random.default_rng(3), allowed)
        self.assertTrue((sampled[0] < sampled[1]).all())
        self.assertEqual(set((sampled[0]*5 + sampled[1]).tolist()), {13, 14, 19})
        with self.assertRaises(ValueError):
            sample_negatives(5, 4, forbidden, np.random.default_rng(3), allowed)

    def test_reserved_pairs_do_not_change_model_states_and_special_tokens_stay_observed(self):
        data = dict(num_nodes=4, train_pos=torch.tensor([[0], [1]]),
                    val_pos=torch.tensor([[0], [2]]), val_neg=torch.tensor([[0], [3]]),
                    cold_nodes=torch.empty(0, dtype=torch.long),
                    tokens=torch.tensor([[0, 24, 2, 1]]*4))
        sampler = SubgraphSampler(data)
        batch = sampler.build([[0, 1, 2, 3]])
        self.assertEqual(batch["state"][0, 0, 2], ABSENT)
        self.assertEqual(batch["state"][0, 0, 3], ABSENT)
        self.assertFalse(batch["edge_supervised"][0, 0, 2])
        self.assertFalse(batch["edge_supervised"][0, 0, 3])
        ids, mask, state, _, _, _ = corrupt(batch, torch.ones(1), torch.ones(1))
        self.assertEqual(mask[0, 0].tolist(), [False, True, False, False])
        self.assertEqual(ids[0, 0].tolist(), [0, 50264, 2, 1])
        self.assertTrue(torch.equal(state, state.transpose(-2, -1)))

    def test_alternative_edge_objectives_reward_correct_ranking(self):
        target = torch.tensor([0, 0, 1])
        good = torch.tensor([-2., -1., 2.])
        for method in ("bce", "balanced_bce", "focal", "bpr"):
            self.assertLess(training_edge_loss(good, target, method),
                            training_edge_loss(-good, target, method))

    def test_degree_shuffle_preserves_degrees_and_protected_pairs(self):
        edges = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
        forbidden = {2, 3}
        shuffled = degree_shuffle(edges, 6, forbidden, 9)
        self.assertTrue(torch.equal(edges.flatten().bincount(minlength=6), shuffled.flatten().bincount(minlength=6)))
        self.assertFalse(set((shuffled[0]*6+shuffled[1]).tolist()) & forbidden)


if __name__ == "__main__":
    unittest.main()
