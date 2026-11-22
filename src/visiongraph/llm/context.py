"""What the segments of one video produced, as lines of text for the LLM.

One line per segment, in media-time order:
  [00:00-00:10 batch] person (p=0.93): One person in a dark jacket walks to the door ...
  [00:10-00:20 batch] nothing detected (p=0.08)
  [00:24-00:28 realtime] could not decode: ...

Compaction keeps a long recording's context small. The algorithm is deliberately simple and kept
here so it can be improved on its own: when `compact_at` segment lines have piled up, the
newest `keep_recent` are kept as they are, and the older ones are folded, together with
the previous summary, into one summary by a short LLM call (`summarize`). The summary is then the
first line:
  [00:00-01:20 summary] One adult in a purple hoodie and glasses sat at the table the whole time ...
"""

import logging
import threading
import time

from ..data import fmt_time

log = logging.getLogger(__name__)


class Context:
    def __init__(self, summarize=None, compact_at=30, keep_recent=10):
        """`summarize(previous_summary or None, [lines]) -> str` folds old lines into a summary;
        without it the context is never compacted."""
        self._lines = {}   # window index -> line, for the windows not summarized yet
        self._spans = {}   # window index -> (start_s, end_s)
        self._lock = threading.Lock()
        self._compacting = threading.Lock()  # one compaction at a time
        self.summarize = summarize
        self.compact_at = compact_at
        self.keep_recent = keep_recent
        self.summary = None        # text of the summary of the compacted windows, or None
        self.summary_span = None   # (start_s, end_s) of the media it covers
        self.compactions = []      # {"lines", "seconds", "error"} per compaction, for the timings

    def add(self, segment, text):
        """Sets the line of `segment` (data.InputVideoSegment), replacing any earlier one."""
        end_s = segment.end_s if segment.end_s is not None else segment.start_s
        line = "[%s-%s %s] %s" % (fmt_time(segment.start_s), fmt_time(end_s), segment.mode,
                                  " ".join(str(text).split()))  # one line, whatever the model wrote
        with self._lock:
            self._lines[segment.index] = line
            self._spans[segment.index] = (segment.start_s, end_s)
            due = self.summarize is not None and len(self._lines) >= self.compact_at
        if due:
            self.compact()
        return line

    def compact(self):
        """Folds all but the newest `keep_recent` lines into the summary. Runs on the calling
        (worker) thread; skipped if another compaction is already running."""
        if not self._compacting.acquire(blocking=False):
            return
        try:
            with self._lock:
                old = sorted(self._lines)[:max(0, len(self._lines) - self.keep_recent)]
                lines = [self._lines[i] for i in old]
                previous = self.summary
            if not old:
                return
            started = time.monotonic()
            try:
                summary = " ".join(str(self.summarize(previous, lines)).split())
            except Exception as e:  # keep the lines: nothing is lost, the next add retries
                log.warning("Context compaction of %d lines failed: %s: %s", len(lines), type(e).__name__, e)
                self.compactions.append({"lines": len(lines), "seconds": round(time.monotonic() - started, 2),
                                         "error": "%s: %s" % (type(e).__name__, e)})
                return
            if not summary:
                return
            with self._lock:
                spans = [self._spans[i] for i in old]
                start = min(s for s, _ in spans)
                end = max(e for _, e in spans)
                if self.summary_span is not None:
                    start = min(start, self.summary_span[0])
                    end = max(end, self.summary_span[1])
                for i in old:
                    del self._lines[i]
                    del self._spans[i]
                self.summary, self.summary_span = summary, (start, end)
            seconds = round(time.monotonic() - started, 2)
            self.compactions.append({"lines": len(lines), "seconds": seconds, "error": None})
            log.info("Context compacted: %d lines into a summary of %s-%s (%.2fs)", len(lines),
                     fmt_time(start), fmt_time(end), seconds)
        finally:
            self._compacting.release()

    def lines(self):
        with self._lock:
            out = [self._lines[i] for i in sorted(self._lines)]
            if self.summary is not None:
                out.insert(0, "[%s-%s summary] %s" % (fmt_time(self.summary_span[0]),
                                                      fmt_time(self.summary_span[1]), self.summary))
            return out

    def text(self):
        return "\n".join(self.lines())

    def __len__(self):
        with self._lock:
            return len(self._lines) + (1 if self.summary is not None else 0)


def llm_summarizer(llm, system_prompt, max_new_tokens=200):
    """A `summarize` function backed by an llm.LLM: one short call, thinking off."""

    def summarize(previous, lines):
        parts = []
        if previous:
            parts.append("Summary of the earlier video:\n" + previous)
        parts.append("Later observations, one per time window:\n" + "\n".join(lines))
        text, _ = llm.generate([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(parts)},
        ], max_new_tokens=max_new_tokens, thinking=False)
        return text

    return summarize
