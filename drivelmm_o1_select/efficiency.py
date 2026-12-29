"""Latency of Prune2Drive on the DriveLMM-o1 efficiency benchmark.

  python -m drivelmm_o1_select.efficiency --output-dir OUT --checkpoint-dir CK --cache-dir CACHE [--configs prune2drive_153]

The harness, protocol and reports are drivelmm_o1_efficiency's (unchanged); this module only registers the method. Tokens are
chosen by the same code as the quality run (T-FPS of all six cameras at once, start token seeded by the question's row in the
split). `Sel. (ms)` runs from the end of the layer before the cut to the start of the cut layer: T-FPS, compaction and the
masks of the shorter sequence. It is part of the prefill time.
"""
import sys

import torch

from drivelmm_o1_efficiency import adapters, runner

from .config import AVERAGE_CONFIGS, CONFIGS, VISUAL, method_config
from .session import SelectionSession

DEFAULT = 'prune2drive_153'


class TimedSelectionSession(SelectionSession):
    """SelectionSession with the session protocol of drivelmm_o1_efficiency.adapters (batch size 1)."""

    def __init__(self, model, method, *, max_prompt_length, max_new_tokens, clock, row_of, visual_tokens=VISUAL):
        self.clock, self.row_of, self._timing, self._begin_event, self._intervals, self._end_hook = clock, row_of, False, None, [], None
        super().__init__(model, method, batch_capacity=1, max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
                         visual_tokens=visual_tokens)
        self._end_hook = model.model.layers[method['before']].register_forward_pre_hook(self._end)

    def _mark(self):
        event = self.clock.event()
        event.record()
        return event

    def _remember(self, module, inputs, output):
        super()._remember(module, inputs, output)
        if self._timing:
            self._begin_event = self._mark()

    def _end(self, module, inputs):
        if self._timing:
            self._intervals.append((self._begin_event, self._mark()))

    @torch.inference_mode()
    def stage(self, row, projected):
        """Everything that happens before the prefill timer starts (transfer, embedding, scatter)."""
        if len(row['input_ids']) > self.max_prompt_length:
            raise ValueError('prompt above the session capacity')
        state, fused = self._input([dict(row, row=self.row_of[row['sample_id']])], projected)
        return dict(state=state, rows=self._rows, original_lengths=fused['original_lengths'], prompt_width=fused['input_ids'].shape[1])

    @torch.inference_mode()
    def prefill_staged(self, prepared):
        self.cache.reset()
        self._groups, self._steps, self._intervals = {}, 0, []
        self._rows, self.original_lengths, self.prompt_width = prepared['rows'], prepared['original_lengths'], prepared['prompt_width']
        self._source, self._disable_pruning = prepared['state'], False
        self._timing = True
        try:
            return self._run_prefill(prepared['state'], use_cache=True)
        finally:
            self._timing = False

    def selection_ms(self):
        """Call after the GPU has been synchronised."""
        return float(sum(start.elapsed_time(end) for start, end in self._intervals))

    def close(self):
        if self._end_hook is not None:
            self._end_hook.remove()
            self._end_hook = None
        super().close()


class TfpsAdapter(adapters.MethodAdapter):
    def __init__(self, method, *, row_of=None, visual_tokens=VISUAL):
        self.name, self.method, self.row_of, self.visual_tokens = method['name'], method, row_of, visual_tokens

    def build_session(self, model, *, max_prompt_length, max_new_tokens, clock):
        if self.row_of is None:
            from drivelmm_o1.data import load_samples
            self.row_of = {s['id']: i for i, s in enumerate(load_samples())}
        return TimedSelectionSession(model, self.method, max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
                                     clock=clock, row_of=self.row_of, visual_tokens=self.visual_tokens)


def register_adapters(output_dir=None):
    """Add the Prune2Drive configs, HAWK 153 and PruneSID-Dyn 153 to the harness (not at import: importing this module must change nothing).
    `output_dir`: where HAWK and PruneSID save the chosen tokens."""
    from . import baseline_efficiency
    for config in CONFIGS + AVERAGE_CONFIGS:
        if config['family'] == 'tfps' and config['name'] not in adapters.available():
            adapters.register(TfpsAdapter(method_config(config['name'])))
    baseline_efficiency.register_adapters(output_dir)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    register_adapters(runner.parse_args(argv).output_dir)
    if not any(a == '--configs' or a.startswith('--configs=') for a in argv):
        argv += ['--configs', DEFAULT]
    runner.main(argv)


if __name__ == '__main__':
    main()
