from argparse import Namespace
import unittest
from unittest.mock import patch

import torch

from scripts.research_twinmask_v6 import Config, LOCKED, combine_gradients, locked_protocol, restrict_edge_queries
from scripts.research_twinmask_v5 import IsolatedTwin, as_log_probs, subset_predictions
from scripts.scientific_v6 import supervision_pool, transfer_development_split
from scripts.test_research_twinmask_v5 import fixture
from twinmask.audit_protocol import keys


class TuningProtocolTests(unittest.TestCase):
    def test_asymmetric_supervision_pools_keep_the_other_class_fixed(self):
        n = 12
        positive, negative = torch.combinations(torch.arange(n), r=2).T[:, :24].split(12, dim=1)
        shared = ({"tokens": torch.ones(n, 3)}, None, (positive,), (negative,))
        args = Namespace(split_seed=3001, edge_pool_seed=None, edge_target_budget=None,
                         positive_budget=3, negative_budget=4)
        low, low_meta = supervision_pool(args, shared)
        args.negative_budget = 9
        high, high_meta = supervision_pool(args, shared)
        positive_keys = keys(positive, n)
        self.assertEqual(set(low.tolist()) & positive_keys, set(high.tolist()) & positive_keys)
        self.assertTrue(set(low.tolist()).issubset(set(high.tolist())))
        self.assertEqual((low_meta["positive_targets"], low_meta["negative_targets"]), (3, 4))
        self.assertEqual((high_meta["positive_targets"], high_meta["negative_targets"]), (3, 9))

    def test_restricted_edge_queries_keep_counts_and_use_only_masked_pool_members(self):
        from types import SimpleNamespace

        case = SimpleNamespace(ids=torch.zeros(5, 1),
                               pairs=torch.tensor([[0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]]),
                               labels=torch.tensor([0, 0, 0, 1, 1, 1]), a_index=torch.arange(5))
        rng = torch.Generator().manual_seed(17)
        chosen = restrict_edge_queries(case, torch.arange(5), torch.tensor([1, 7, 13]), rng)
        self.assertEqual(chosen.tolist(), [0, 0, 0, 3, 3])
        self.assertEqual(case.labels[chosen].bincount().tolist(), [3, 2])

    def test_transfer_repartition_excludes_reserved_targets(self):
        n = 40
        pairs = torch.combinations(torch.arange(n), r=2).T
        base, *targets = pairs[:, :56].split([20, 6, 6, 6, 6, 6, 6], 1)
        data = {"tokens": torch.ones(n, 17)}
        args = Namespace(split_seed=3003)
        with patch("scripts.scientific_v6.shared_data",
                   return_value=(data, base, targets[:3], targets[3:], {})) as search:
            _, graph, pos, neg, _, (fit, dev, reserve) = transfer_development_split(args)
        self.assertEqual(search.call_args.args[0].split_seed, 3001)
        self.assertEqual(args.split_seed, 3003)
        self.assertEqual(keys(torch.cat((graph, *pos[:2]), 1), n),
                         keys(torch.cat((base, *targets[:2]), 1), n))
        self.assertEqual(keys(torch.cat(neg[:2], 1), n), keys(torch.cat(targets[3:5], 1), n))
        torch.testing.assert_close(pos[2], targets[2])
        torch.testing.assert_close(neg[2], targets[5])
        order = torch.randperm(n, generator=torch.Generator().manual_seed(3018))
        torch.testing.assert_close(reserve, order[32:])
        torch.testing.assert_close(torch.cat((fit, dev)).sort().values, order[:32].sort().values)

    def test_locked_targets_are_disjoint_from_search_and_each_other(self):
        n = 40
        graph = torch.combinations(torch.arange(n), r=2).T
        base, fit, dev, hidden, nfit, ndev, ntest = graph[:, :140].split([32, 12, 12, 24, 12, 12, 36], 1)
        ntest = ntest[:, :hidden.shape[1]]
        protocol = (dict(tokens=torch.ones(n, 17)), base, (fit, dev, hidden), (nfit, ndev, ntest), {})
        folds = [locked_protocol(protocol, split) for split in LOCKED]
        for row in folds:
            _, observed, positive, negative, _, (fit_nodes, dev_nodes, test_nodes) = row
            self.assertFalse(keys(positive[-1], n) & keys(torch.cat((base, fit, dev, observed), 1), n))
            self.assertFalse(keys(negative[-1], n) & keys(torch.cat((nfit, ndev), 1), n))
            self.assertFalse(torch.isin(test_nodes, torch.cat((fit_nodes, dev_nodes))).any())
        self.assertFalse(keys(folds[0][2][-1], n) & keys(folds[1][2][-1], n))
        self.assertFalse(torch.isin(folds[0][-1][-1], folds[1][-1][-1]).any())

    def test_gradient_projection(self):
        x, y = torch.tensor([1., 0.]), torch.tensor([-1., 1.])
        torch.testing.assert_close(combine_gradients(x, y, "pcgrad"), torch.tensor([.5, 1.5]))
        torch.testing.assert_close(combine_gradients(x, x, "pcgrad"), 2*x)
        self.assertTrue(torch.isfinite(combine_gradients(x, -x, "cagrad")).all())

    def test_shared_adapter_couples_objectives_with_fusion_off(self):
        case, _ = fixture()
        model = IsolatedTwin(10, share_adapter=True).eval()
        model.directions = (0., 0.)
        (text, text_off), (edge, edge_off) = model.predict(case)
        torch.testing.assert_close(text, text_off)
        torch.testing.assert_close(edge, edge_off)
        adapter = model.shared_adapter.weight
        text_grad, = torch.autograd.grad(text.square().mean(), adapter, retain_graph=True)
        edge_grad, = torch.autograd.grad(edge.square().mean(), adapter)
        for grad in (text_grad, edge_grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0.)

    def test_edge_stop_gradient_preserves_messages_and_trains_the_projection(self):
        case, _ = fixture()
        model = IsolatedTwin(10, share_adapter=True).eval()
        model.directions = (0., 1.)
        edge = model.predict(case)[1][0]
        model.detach_cross = True
        detached = model.predict(case)[1][0]
        torch.testing.assert_close(edge, detached)
        embedding, fusion, adapter = torch.autograd.grad(
            detached.square().mean(),
            (model.emb.weight, model.e_fuse.weight, model.shared_adapter.weight),
            allow_unused=True,
        )
        self.assertIsNone(embedding)
        self.assertGreater(fusion.norm().item(), 0.)
        self.assertGreater(adapter.norm().item(), 0.)

    @torch.no_grad()
    def test_learned_fusion_has_full_subset_equivalence(self):
        case, _ = fixture()
        model = IsolatedTwin(10, text_encoder="transformer", structural_stats=True).eval()
        model.gate_logits = torch.nn.Parameter(torch.tensor([-.3, .7]))
        joint = model.predict(case)
        for direction, scores_, n in zip(("text", "edge"), joint, (8, 2)):
            scores, *_ = subset_predictions(model, case, direction, torch.arange(n))
            torch.testing.assert_close(scores[-1], as_log_probs(scores_[0], direction))
        self.assertEqual(Config().vocab_limit, 1024)


if __name__ == "__main__":
    unittest.main()
