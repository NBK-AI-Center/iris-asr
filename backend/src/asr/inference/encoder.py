"""gigaam's encoder on a card: the same bits with a third of the commands.

PyTorch runs gigaam's Zapformer as 2,700 commands for any batch. A piece alone waits for
the CPU that sends them, and half the time of a large batch goes into reading and
writing numbers between the matrix products. Here the products, the attention and the
convolutions are PyTorch's own, called as gigaam calls them: another shape, another
order of the numbers in memory or a bias added apart is another program of the card, and
another last bit. Everything between two of them is one command (kernels.cu), done in
place where it can be. It rounds as gigaam's steps do under autocast, so a batch gets
the same bits (ADR 0023).
"""

import copy
import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import structlog
import torch
from gigaam.encoder import RoPETable
from torch import Tensor
from torch.nn import functional

from asr.inference.audio import SAMPLE_RATE
from asr.inference.kernels import Send

HALF = torch.float16
# Attention reads its mask by eight numbers.
ALIGNED = 8
# Seconds of the pieces the card proves itself on: a batch with silence after the
# shorter ones, and a piece alone.
PROOFS = ((2.9, 0.8, 4.12), (1.37,))

log = structlog.stdlib.get_logger("encoder")


@dataclass(frozen=True, slots=True)
class _Linear:
    """A linear layer."""

    weight: Tensor
    bias: Tensor

    def __call__(self, x: Tensor) -> Tensor:
        return functional.linear(x, self.weight, self.bias)


@dataclass(frozen=True, slots=True)
class _Feed:
    """The two products of a feed-forward module."""

    inner: _Linear
    outer: _Linear


@dataclass(frozen=True, slots=True)
class _Layer:
    """The weights of one layer."""

    first: _Feed
    attention_scale: Tensor
    queries_keys: _Linear
    values_gates: _Linear
    attention_out: _Linear
    convolution_in: _Linear
    convolution: _Linear
    mean_weights: Tensor
    convolution_out: _Linear
    second: _Feed
    scale: Tensor
    # What the language changes after the layer, if anything.
    film: Any | None
    # The layer's share in the output of its stack.
    share: float


@dataclass(frozen=True, slots=True)
class _Stack:
    """Layers of one width."""

    layers: list[_Layer]
    # Frames that go together as one.
    factor: int
    heads: int
    project: Tensor
    input_scale: float
    input_share: float
    # Rotary positions, frame by frame.
    cosines: Tensor
    sines: Tensor


@dataclass(frozen=True, slots=True)
class _Frames:
    """Which frames of a batch belong to its pieces, as each step takes it."""

    # 1 or 0 for each frame; none if all of them do.
    valid: Tensor | None
    # Their number in each piece.
    counts: Tensor
    # What attention adds: 0 or minus infinity.
    mask: Tensor
    # The same for the mean: 1 or 0 for each pair of frames.
    context: Tensor


def card_encoder(model: Any, send: Send) -> Encoder | None:
    """The encoder for the card the model lies on. None if the card does not run it or
    gives other bits than gigaam's own steps: then those run."""
    try:
        encoder = Encoder(model, send)
        if all(_same(model, encoder, seconds) for seconds in PROOFS):
            return encoder
        reason = "other bits"
    # A card that is broken stops gigaam's steps too, and with them the start.
    except RuntimeError as error:
        reason = str(error)
    log.warning("the encoder runs by gigaam's own steps", reason=reason)
    return None


class Encoder:
    """The forward pass of a gigaam model whose encoder lies on a card in float16."""

    @torch.inference_mode()
    def __init__(self, model: Any, send: Send) -> None:
        self._model, self._send = model, send
        encoder = model.encoder
        front, first = encoder.encoder_embed, encoder.encoder.encoders[0].layers[0]
        self._front = front
        # Every number float16 has, and what gigaam's functions make of it.
        numbers = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
        every = torch.from_numpy(numbers).to(first.norm.weight.device)
        self._swish = first.feed_forward1.activation(every)
        self._front_swish = front.convnext.activation(every)
        self._sigmoid = every.sigmoid()
        self._roots = (every + first.norm.eps).float().rsqrt()
        self._stacks = _stacks(encoder)
        # The vectors of the tags are made beside the card: there each costs a dozen
        # commands, and one stream would not wait until another has made it.
        beside = copy.deepcopy(model.language_embedding).cpu()
        self._tag = functools.lru_cache(maxsize=256)(beside._vector)

    def __call__(
        self, waves: Tensor, lengths: Tensor, languages: Sequence[str], *, padded: bool
    ) -> tuple[Tensor, Tensor]:
        """As model.forward(waves, lengths, languages). padded: whether some pieces are
        shorter than the longest."""
        tags = torch.stack([self._tag(tag) for tag in languages])
        if waves.is_cuda:
            tags = tags.pin_memory().to(waves.device, non_blocking=True)
        language = self._model.language_embedding.forward_for_export(tags)
        x, lengths = self._model.preprocessor(waves, lengths)
        x, lengths = self._frontend(x, lengths, padded=padded)
        size = x.shape[1]
        # The stacks that join frames need a whole number of groups.
        rest = -size % max(stack.factor for stack in self._stacks)
        if rest:
            x = functional.pad(x, (0, 0, 0, rest))
        inside = _inside(lengths, x.shape[1])
        frames = {
            factor: _frames(inside[:, ::factor], full=not padded and rest < factor)
            for factor in {1, *(stack.factor for stack in self._stacks)}
        }
        hint = language.to(HALF)
        for stack in self._stacks:
            x = self._run(stack, x, frames, hint)
        encoded = self._model.encoder.encoder.out_norm(x[:, :size]).transpose(1, 2)
        if self._model.language_fusion is not None:
            encoded = self._model.language_fusion(encoded, language)
        return encoded, lengths

    def _frontend(
        self, x: Tensor, lengths: Tensor, *, padded: bool
    ) -> tuple[Tensor, Tensor]:
        """(pieces, mels, frames) to (pieces, frames / 4, width)."""
        front = self._front
        x = x.transpose(1, 2)
        valid = _inside(lengths, x.shape[1]).to(HALF) if padded else None
        if valid is not None:
            x = x * valid.unsqueeze(-1)
        x = functional.pad(x.unsqueeze(1), (1, 1, 2, 0)).to(HALF)
        for conv in (front.conv1, front.conv2, front.conv3):
            x = functional.conv2d(x, conv.weight, None, conv.stride, conv.padding)
            if conv.stride[0] > 1:
                lengths = (lengths + 1) // 2
                valid = _inside(lengths, x.shape[2]).to(HALF) if padded else None
            self._activate_maps(x, conv.bias, self._swish, valid)
        x = x + self._mix_maps(x)
        x = front.out(x.transpose(1, 2).flatten(2))
        return x if valid is None else x * valid.unsqueeze(-1), lengths

    def _mix_maps(self, x: Tensor) -> Tensor:
        mix = self._front.convnext
        x = mix.depthwise_conv(functional.pad(x, (1, 1, 2, 0)))
        x = functional.conv2d(x, mix.pointwise_conv1.weight)
        self._activate_maps(x, mix.pointwise_conv1.bias, self._front_swish, None)
        mixed: Tensor = mix.pointwise_conv2(x)
        return mixed

    def _activate_maps(
        self, x: Tensor, bias: Tensor, table: Tensor, valid: Tensor | None
    ) -> None:
        pieces, channels, frames, bins = x.shape
        sizes = channels, frames, bins
        rows, columns = pieces * channels, frames * bins
        self._send("activate_maps", rows, columns, x, bias, table, valid, *sizes)

    def _run(
        self, stack: _Stack, x: Tensor, frames: dict[int, _Frames], language: Tensor
    ) -> Tensor:
        """One stack: (pieces, frames, width) in and out."""
        pieces, size, _ = x.shape
        valid = frames[1].valid if stack.factor > 1 else None
        if valid is not None:
            x = x * valid.view(pieces, size, 1)
        x = x.reshape(pieces, size // stack.factor, -1)
        stream, given, squares, bypass = self._enter(stack, x)
        # The stream with what the modules of a layer have added to it.
        total = torch.empty_like(stream)
        for number, layer in enumerate(stack.layers):
            # The first layer gets float16 and computes in it, as in gigaam.
            coarse = number == 0
            join = functools.partial(
                self._join, total=total, given=given, coarse=coarse
            )
            mean = squares.mean(-1, keepdim=True)
            # Its memory is that of the total: free only now.
            del squares
            join(stream, self._feed(layer.first, given))
            scaled = self._normalize(stream, mean, layer.attention_scale, coarse=coarse)
            join(total, self._attend(stack, layer, scaled, given, frames[stack.factor]))
            join(total, self._convolve(layer, given, frames[stack.factor]))
            fed = self._feed(layer.second, given)
            # The layer's input is not read after its squares: they take its place.
            squares = torch.empty_like(given) if coarse else stream
            self._settle(total, stream, fed, squares, coarse=coarse)
            mean, squares = squares.mean(-1, keepdim=True), stream
            film = None if layer.film is None else layer.film(language)
            self._leave(layer, total, mean, film, given, squares, bypass, coarse=coarse)
            stream, total = total, stream
        x = x + functional.linear(bypass.to(HALF), stack.project.t())
        return x.reshape(pieces, size, -1)

    def _feed(self, feed: _Feed, x: Tensor) -> Tensor:
        x = feed.inner(x)
        rows, width = _rows(x)
        self._send("activate", rows, width, x, self._swish, width)
        return feed.outer(x)

    def _attend(
        self, stack: _Stack, layer: _Layer, scaled: Tensor, x: Tensor, frames: _Frames
    ) -> Tensor:
        pieces, size, _ = x.shape
        turned = layer.queries_keys(scaled)
        self._rotate(turned, stack)
        values, inner, outer = layer.values_gates(x).chunk(3, -1)
        self._gate(values, inner)
        queries, keys, values = (
            part.view(pieces, size, stack.heads, -1).transpose(1, 2)
            for part in (*turned.chunk(2, -1), values)
        )
        heard = functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=frames.mask
        )
        heard = heard.transpose(1, 2).reshape(outer.shape)
        self._gate(heard, outer)
        return layer.attention_out(heard)

    def _convolve(self, layer: _Layer, x: Tensor, frames: _Frames) -> Tensor:
        x = layer.convolution_in(x)
        by_frame, by_channel = self._part(x, frames.valid)
        sums = frames.context @ by_frame
        kernel = layer.convolution.weight
        y = functional.conv1d(
            by_channel, kernel, padding=kernel.shape[-1] // 2, groups=len(kernel)
        )
        # As gigaam's numbers lie for this product: channel by channel.
        self._finish(layer, x, y, sums, frames.counts, by_channel)
        return layer.convolution_out(by_channel.transpose(1, 2))

    # The commands of kernels.cu, one each.

    def _enter(self, stack: _Stack, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The stream, the same as the products take it, its squares, and what goes past
        the layers."""
        x = functional.linear(x, stack.project)
        rows, width = _rows(x)
        wide = functools.partial(torch.empty_like, x, dtype=torch.float32)
        stream, given = wide(), torch.empty_like(x)
        squares, bypass = torch.empty_like(x), wide()
        outs = stream, given, squares, bypass
        scales = stack.input_scale, stack.input_share
        self._send("enter", rows, width, x, *outs, *scales, width)
        return outs

    def _join(
        self,
        stream: Tensor,
        y: Tensor,
        *,
        total: Tensor,
        given: Tensor,
        coarse: bool,
    ) -> None:
        rows, width = _rows(given)
        ends = total, given, width, int(coarse)
        self._send("join", rows, width, stream, y, *ends)

    def _normalize(
        self, x: Tensor, mean: Tensor, scale: Tensor, *, coarse: bool
    ) -> Tensor:
        rows, width = _rows(x)
        out = torch.empty_like(x, dtype=HALF)
        ends = scale, out, width, int(coarse)
        self._send("normalize", rows, width, x, mean, self._roots, *ends)
        return out

    def _rotate(self, x: Tensor, stack: _Stack) -> None:
        rows, width = _rows(x)
        size, pairs = x.shape[1], stack.cosines.shape[1]
        ends = stack.cosines, stack.sines, size, width, pairs
        self._send("rotate", rows, width // 2, x, *ends)

    def _gate(self, x: Tensor, gates: Tensor) -> None:
        rows, width = _rows(x)
        ends = gates, gates.stride(1), self._sigmoid, width
        self._send("gate", rows, width, x, x.stride(1), *ends)

    def _part(self, x: Tensor, valid: Tensor | None) -> tuple[Tensor, Tensor]:
        """The first half of each row: frame by frame, and channel by channel."""
        pieces, size, width = x.shape[0], x.shape[1], x.shape[2] // 2
        outs = x.new_empty(pieces, size, width), x.new_empty(pieces, width, size)
        ends = valid, *outs, size, width
        self._send("part", pieces * size, width, x, *ends)
        return outs

    def _finish(
        self,
        layer: _Layer,
        x: Tensor,
        convolved: Tensor,
        sums: Tensor,
        counts: Tensor,
        out: Tensor,
    ) -> None:
        pieces, width, size = out.shape
        mean = sums, counts, layer.mean_weights
        ends = x, self._sigmoid, self._swish, out, size, width
        starts = convolved, layer.convolution.bias
        self._send("finish", pieces * size, width, *starts, *mean, *ends)

    def _settle(
        self,
        total: Tensor,
        start: Tensor,
        y: Tensor,
        squares: Tensor,
        *,
        coarse: bool,
    ) -> None:
        rows, width = _rows(total)
        ends = squares, width, int(coarse)
        self._send("settle", rows, width, total, start, y, *ends)

    def _leave(
        self,
        layer: _Layer,
        total: Tensor,
        mean: Tensor,
        film: Tensor | None,
        given: Tensor,
        squares: Tensor,
        bypass: Tensor,
        *,
        coarse: bool,
    ) -> None:
        rows, width = _rows(total)
        norm = mean, self._roots, layer.scale, film
        ends = layer.share, total.shape[1], width, int(coarse)
        self._send("leave", rows, width, total, *norm, given, squares, bypass, *ends)


def _rows(x: Tensor) -> tuple[int, int]:
    pieces, size, width = x.shape
    return pieces * size, width


def _inside(lengths: Tensor, size: int) -> Tensor:
    """(pieces, frames): whether the frame is before the end of the piece."""
    return torch.arange(size, device=lengths.device)[None] < lengths[:, None]


def _frames(inside: Tensor, *, full: bool) -> _Frames:
    pieces, size = inside.shape
    room = size + -size % ALIGNED
    mask = torch.zeros(pieces, 1, 1, room, dtype=HALF, device=inside.device)
    mask = mask[..., :size].masked_fill_(~inside[:, None, None], -torch.inf)
    return _Frames(
        None if full else inside.to(HALF).flatten(),
        inside.sum(1).clamp_min(1).float(),
        mask.expand(pieces, 1, size, size),
        inside[:, None].expand(pieces, size, size).to(HALF),
    )


def _stacks(encoder: Any) -> list[_Stack]:
    """The weights of gigaam's modules, in the order the steps need them."""
    stacks, films = [], dict(encoder.language_film.projections.items())
    number = 0
    for stack, factor in zip(
        encoder.encoder.encoders, encoder.downsampling_factor, strict=True
    ):
        input_share, *shares = stack.residual_scales.tolist()
        layers = []
        for layer, share in zip(stack.layers, shares, strict=True):
            layers.append(_layer(layer, films.get(str(number)), share))
            number += 1
        attention = stack.layers[0].self_attn
        key = RoPETable.key(attention.qdim, encoder.max_seq_len)
        table = encoder.encoder.rope_bank.tables[key]
        stacks.append(
            _Stack(
                layers,
                factor,
                attention.heads,
                stack.proj.weight * stack.proj.weight_scale,
                stack.input_scale.item(),
                input_share,
                table.cos[0, 0],
                table.sin[0, 0],
            )
        )
    return stacks


def _layer(layer: Any, film: Any | None, share: float) -> _Layer:
    attention, convolution = layer.self_attn, layer.conv_module
    return _Layer(
        _feed(layer.feed_forward1),
        attention.in_norm.weight,
        _linear(attention.qk_in_proj),
        _linear(attention.vg_in_proj),
        _linear(attention.out_proj),
        _linear(convolution.in_proj),
        _linear(convolution.depthwise_conv),
        convolution.weighted_mean.weights,
        _linear(convolution.out_proj),
        _feed(layer.feed_forward2),
        layer.norm.weight,
        film,
        share,
    )


def _feed(module: Any) -> _Feed:
    return _Feed(_linear(module.in_proj), _linear(module.out_proj))


def _linear(module: Any) -> _Linear:
    return _Linear(module.weight, module.bias)


@torch.inference_mode()
def _same(model: Any, encoder: Encoder, seconds: Sequence[float]) -> bool:
    """Whether both give the same bits for a batch of noise."""
    device = model.language_embedding.weight.device
    sizes = [int(part * SAMPLE_RATE) for part in seconds]
    noise = np.random.default_rng(0)
    waves = torch.zeros(len(sizes), max(sizes))
    for row, size in zip(waves, sizes, strict=True):
        row[:size] = torch.from_numpy(noise.normal(0.0, 0.1, size))
    batch = waves.to(device), torch.tensor(sizes, device=device)
    languages = ["auto", *model.language_embedding.languages][: len(sizes)]
    expected, _ = model.forward(*batch, languages)
    found, _ = encoder(*batch, languages, padded=len(sizes) > 1)
    return torch.equal(expected, found)
