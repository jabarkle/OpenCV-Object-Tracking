"""Focused behavior tests for multi-object track cleanup."""

import unittest

import numpy as np

from core.tracker import (
    DRIFT_GRACE_FRAMES,
    MultiTracker,
    TrackedObject,
    _appearance_signature,
)


class _StubTracker:
    def __init__(self, ok, box):
        self.result = ok, box

    def update(self, _frame):
        return self.result


class _SequenceTracker:
    def __init__(self, boxes):
        self.boxes = iter(boxes)

    def update(self, _frame):
        return True, next(self.boxes)


def _tracked_object(tracker, bbox=(10, 10, 20, 20)):
    return TrackedObject(1, bbox, (0, 255, 0), _cv_tracker=tracker)


class TrackCleanupTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 100, 3), np.uint8)
        self.multi = MultiTracker()

    def test_failed_track_is_removed(self):
        self.multi.objects.append(_tracked_object(_StubTracker(False, (0, 0, 0, 0))))

        self.multi.update(self.frame)

        self.assertEqual(self.multi.objects, [])

    def test_track_fully_outside_frame_is_removed(self):
        self.multi.objects.append(
            _tracked_object(_StubTracker(True, (101, 20, 15, 15)))
        )

        self.multi.update(self.frame)

        self.assertEqual(self.multi.objects, [])

    def test_partially_visible_track_is_kept(self):
        self.multi.objects.append(
            _tracked_object(
                _StubTracker(True, (95, 20, 15, 15)),
                bbox=(90, 20, 15, 15),
            )
        )

        self.multi.update(self.frame)

        self.assertEqual(len(self.multi.objects), 1)
        self.assertEqual(self.multi.objects[0].bbox, (95, 20, 15, 15))

    def test_track_pinned_to_edge_after_outward_motion_is_removed(self):
        boxes = [(85, 20, 15, 15)] + [(85, 20, 15, 15)] * 9
        self.multi.objects.append(
            _tracked_object(_SequenceTracker(boxes), bbox=(80, 20, 15, 15))
        )

        for _ in boxes:
            self.multi.update(self.frame)

        self.assertEqual(self.multi.objects, [])

    def test_stationary_object_already_at_edge_is_not_removed(self):
        boxes = [(85, 20, 15, 15)] * 12
        self.multi.objects.append(
            _tracked_object(_SequenceTracker(boxes), bbox=(85, 20, 15, 15))
        )

        for _ in boxes:
            self.multi.update(self.frame)

        self.assertEqual(len(self.multi.objects), 1)

    def test_motion_along_edge_cancels_exit_cleanup(self):
        boxes = [(85, 20, 15, 15), (85, 25, 15, 15)] + [(85, 25, 15, 15)] * 10
        self.multi.objects.append(
            _tracked_object(_SequenceTracker(boxes), bbox=(80, 20, 15, 15))
        )

        for _ in boxes:
            self.multi.update(self.frame)

        self.assertEqual(len(self.multi.objects), 1)

    def test_repeated_appearance_mismatch_removes_drifted_track(self):
        initial = np.zeros_like(self.frame)
        initial[20:40, 20:40] = (0, 0, 255)
        changed = np.zeros_like(self.frame)
        changed[20:40, 20:40] = (255, 0, 0)
        tracker = _StubTracker(True, (20, 20, 20, 20))
        obj = _tracked_object(tracker, bbox=(20, 20, 20, 20))
        obj._appearance = _appearance_signature(initial, obj.bbox)
        self.multi.objects.append(obj)

        for _ in range(DRIFT_GRACE_FRAMES):
            self.multi.update(changed)

        self.assertEqual(self.multi.objects, [])

    def test_brief_appearance_mismatch_can_recover(self):
        initial = np.zeros_like(self.frame)
        initial[20:40, 20:40] = (0, 0, 255)
        changed = np.zeros_like(self.frame)
        changed[20:40, 20:40] = (255, 0, 0)
        tracker = _StubTracker(True, (20, 20, 20, 20))
        obj = _tracked_object(tracker, bbox=(20, 20, 20, 20))
        obj._appearance = _appearance_signature(initial, obj.bbox)
        self.multi.objects.append(obj)

        for _ in range(DRIFT_GRACE_FRAMES - 1):
            self.multi.update(changed)
        self.multi.update(initial)

        self.assertEqual(len(self.multi.objects), 1)
        self.assertEqual(self.multi.objects[0]._drift_frames, 0)

    def test_repeated_implausible_jump_removes_track(self):
        red_frame = np.zeros_like(self.frame)
        red_frame[70:90, 70:90] = (0, 0, 255)
        tracker = _StubTracker(True, (70, 70, 20, 20))
        obj = _tracked_object(tracker, bbox=(10, 10, 20, 20))
        obj._appearance = _appearance_signature(red_frame, (70, 70, 20, 20))
        self.multi.objects.append(obj)

        for _ in range(DRIFT_GRACE_FRAMES):
            self.multi.update(red_frame)

        self.assertEqual(self.multi.objects, [])


if __name__ == "__main__":
    unittest.main()
