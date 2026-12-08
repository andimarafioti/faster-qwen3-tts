from types import SimpleNamespace

import pytest
import torch

from faster_qwen3_tts.talker_graph import TalkerGraph


def make_graph(device, dtype, max_len, window):
    # The mask table does not need model weights or a captured CUDA graph.
    graph = TalkerGraph.__new__(TalkerGraph)
    graph.model = SimpleNamespace(config=SimpleNamespace(sliding_window=window))
    graph.device = device
    graph.dtype = dtype
    graph.max_seq_len = max_len
    graph.attn_mask = None
    graph.attn_mask_table = None
    graph._mask_key = None
    graph.rope_deltas = torch.zeros(1, 1, device=device)
    return graph


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length, window", [(1, None), (7, None), (7, 1), (7, 3), (7, 10)])
@pytest.mark.parametrize("left_padding", [(0,), (2,), (0, 2)])
def test_decode_masks_match_additive_attention_bias(device, dtype, length, window, left_padding):
    graph = make_graph(device, dtype, length, window)
    graph._build_attention_masks(left_padding)
    keys = torch.arange(length, device=device)
    for query in range(length):
        graph._set_attention_mask(query)
        expected = torch.full((len(left_padding), 1, 1, length), torch.finfo(dtype).min,
                              dtype=dtype, device=device)
        for batch, first_key in enumerate(left_padding):
            first = max(first_key, query - window + 1) if window is not None else first_key
            expected[batch, 0, 0, (keys >= first) & (keys <= query)] = 0
        assert graph.attn_mask.shape == expected.shape
        assert graph.attn_mask.dtype == expected.dtype
        assert torch.equal(graph.attn_mask, expected)


def test_capture_table_reused_until_left_padding_changes():
    graph = make_graph("cpu", torch.bfloat16, 8, None)
    graph._build_attention_masks()  # Initial CUDA graph capture uses no padding.
    original = graph.attn_mask_table
    storage = original[0].untyped_storage()
    assert storage.nbytes() == (2 * graph.max_seq_len - 1) * original[0].element_size()
    assert all(row.untyped_storage().data_ptr() == storage.data_ptr() for row in original)
    graph_address = graph.attn_mask.data_ptr()
    graph.set_generation_state(torch.ones(1, 3), torch.tensor([3.0]))
    assert graph.attn_mask_table is original
    assert graph.rope_deltas.item() == 3

    graph.set_generation_state(torch.tensor([[0, 1, 1]]), None)
    padded = graph.attn_mask_table
    assert padded is not original
    graph._set_attention_mask(3)
    assert graph.attn_mask[0, 0, 0, 0] == torch.finfo(graph.dtype).min
    graph.set_generation_state(torch.tensor([[0, 1]]), None)
    assert graph.attn_mask_table is padded
    graph.set_generation_state(None, None)
    graph._set_attention_mask(3)
    assert graph.attn_mask[0, 0, 0, 0] == 0
    assert graph.attn_mask.data_ptr() == graph_address
    assert graph.rope_deltas.item() == 0
