"""Reproducible fuel v2b measurement/tracker checks, without archive or device I/O."""
import unittest

import numpy as np
from PIL import Image

from dawn_rl.fuel_vision import RefuelTracker, estimate


GREEN = np.array([24, 254, 1], dtype=np.uint8)
CYAN = np.array([170, 233, 255], dtype=np.uint8)


def gauge(width=64, *, boundary_fill=None):
    """Draw only the documented normalized HUD geometry for behavioral tests."""
    rgb = np.zeros((540, 1200, 3), dtype=np.uint8)
    rgb[10:34, 174:310] = CYAN
    rgb[10:34, 174:174+width] = GREEN
    if boundary_fill is not None:
        rgb[10:34, 174+width] = np.rint(
            GREEN.astype(float)*boundary_fill + CYAN.astype(float)*(1-boundary_fill)
        ).astype(np.uint8)
    return rgb


def measurement(fuel):
    return {'accepted': True, 'fill_fraction': fuel}


def tick(tracker, fuel, step, **extra):
    args = dict(timestamp=step*.1, sequence_id=step*6, episode_id='e1',
                stream_id='s1', state='gameplay', stream_contiguous=True)
    args.update(extra)
    return tracker.update(measurement(fuel), **args)


class TestFuelGauge(unittest.TestCase):
    def test_native_and_recorded_resolutions_agree(self):
        for width, blend in [(0, None), (64, None), (130, .5), (136, None)]:
            native = gauge(width, boundary_fill=blend)
            recorded = np.asarray(Image.fromarray(native).resize((2400,1080), Image.Resampling.NEAREST))
            a, b = estimate(native), estimate(recorded)
            self.assertTrue(a['accepted'], a)
            self.assertTrue(b['accepted'], b)
            self.assertLessEqual(abs(a['fill_end_x']-b['fill_end_x']), 1.0)

    def test_empty_and_full_have_exact_bounds(self):
        before, after = estimate(gauge(0)), estimate(gauge(136))
        self.assertTrue(before['accepted'])
        self.assertEqual((before['fill_end_x'],before['fill_fraction']), (174,0.0))
        self.assertTrue(after['accepted'])
        self.assertEqual((after['fill_end_x'],after['fill_fraction']), (310,1.0))

    def test_external_non_gameplay_rejects_every_fuel_level(self):
        for width in [0,2,64,130,136]:
            self.assertFalse(estimate(gauge(width),known_gameplay=False)['accepted'])

    def test_missing_or_occluded_gauge_abstains(self):
        rgb=gauge(64)
        rgb[4:40,168:318]=0
        self.assertFalse(estimate(rgb)['accepted'])
        rgb=gauge(64);rgb[7:9,177:307]=255
        self.assertFalse(estimate(rgb)['accepted'])

    def test_invalid_geometry_and_dtype_abstain(self):
        for rgb in [None,np.zeros((100,100,3),np.uint8),np.zeros((540,1200,3),float)]:
            self.assertFalse(estimate(rgb)['accepted'])

    def test_short_cyan_tails_allow_only_a_measured_single_pixel_blend(self):
        # These tail widths reproduce the concrete v2 failure geometry; the
        # color mixture is synthetic and does not derive from new holdouts.
        for width in [121,130]:
            for blend in [.25,.5,.75]:
                result=estimate(gauge(width,boundary_fill=blend))
                self.assertTrue(result['accepted'],result)
                self.assertLessEqual(abs(result['fill_end_x']-(174+width+blend)),.5)
                # For .25/.75 the fixed masks may classify the column as solid;
                # .5 is deliberately between both solid-color masks.
                if blend==.5:
                    self.assertLessEqual(abs(result['fill_end_x']-(174+width+blend)),.01)
                    self.assertEqual(result['quality']['boundary_transition_width_px'],1)
                    self.assertGreaterEqual(result['quality']['boundary_blend_support_rows'],4)
                    self.assertEqual(result['quality']['cyan_suffix_coverage'],1)

    def test_boundary_occlusion_is_not_mistaken_for_antialiasing(self):
        for color in [(0,0,0),(255,255,255),(128,128,128),(0,0,255)]:
            rgb=gauge(130,boundary_fill=.5);rgb[10:34,304]=color
            result=estimate(rgb)
            self.assertFalse(result['accepted'],result)
            self.assertEqual(result['quality']['boundary_transition_width_px'],0)

    def test_two_column_boundary_gap_is_not_repaired(self):
        rgb=gauge(130,boundary_fill=.5)
        rgb[10:34,305]=rgb[10:34,304]
        result=estimate(rgb)
        self.assertFalse(result['accepted'],result)
        self.assertEqual(result['quality']['boundary_transition_width_px'],0)

    def test_interpolation_does_not_override_external_unknown(self):
        result=estimate(gauge(130,boundary_fill=.5),known_gameplay=False)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'],'not_known_gameplay')


class TestRefuelTracker(unittest.TestCase):
    def test_sustained_rise_emits_once(self):
        t=RefuelTracker()
        events=[tick(t,v,i) for i,v in enumerate([.1,1,.99,.98,.97,.97,.96])]
        self.assertEqual(sum(e is not None for e in events),1)
        self.assertEqual(events[3]['kind'],'refuel')

    def test_exact_quarter_threshold(self):
        t=RefuelTracker()
        events=[tick(t,v,i) for i,v in enumerate([.1,.35,.35,.35])]
        self.assertIsNotNone(events[-1])

    def test_initial_full_never_emits(self):
        t=RefuelTracker()
        self.assertTrue(all(tick(t,1,i) is None for i in range(10)))

    def test_isolated_spike_never_emits(self):
        t=RefuelTracker()
        self.assertTrue(all(tick(t,v,i) is None for i,v in enumerate([.1,1,.1,.1,.1])))

    def test_small_or_gradual_increase_never_emits(self):
        for levels in [[.1,.34,.34,.34],[.1,.2,.3,.4,.5]]:
            t=RefuelTracker()
            self.assertTrue(all(tick(t,v,i) is None for i,v in enumerate(levels)))

    def test_non_gameplay_and_abstention_clear_baseline(self):
        for state in ['paused','terminal','unknown','menu','promotion','bonus']:
            t=RefuelTracker();tick(t,.1,0)
            self.assertIsNone(tick(t,.1,1,state=state))
            self.assertTrue(all(tick(t,1,i) is None for i in [2,3,4,5]))
        t=RefuelTracker();tick(t,.1,0)
        t.update({'accepted':False,'fill_fraction':None},timestamp=.1,sequence_id=6,
                 episode_id='e1',stream_id='s1',state='gameplay',stream_contiguous=True)
        self.assertTrue(all(tick(t,1,i) is None for i in [2,3,4,5]))

    def test_reset_episode_or_stream_cannot_be_refuel(self):
        for change in [{'episode_id':'e2'},{'stream_id':'s2'}]:
            t=RefuelTracker();tick(t,.1,0)
            self.assertTrue(all(tick(t,1,i,**change) is None for i in [1,2,3,4]))
        t=RefuelTracker();tick(t,.1,0);t.reset()
        self.assertTrue(all(tick(t,1,i) is None for i in [1,2,3,4]))

    def test_discontinuity_and_gap_clear_baseline(self):
        t=RefuelTracker();tick(t,.1,0)
        self.assertIsNone(tick(t,1,1,stream_contiguous=False))
        self.assertTrue(all(tick(t,1,i) is None for i in [2,3,4,5]))
        t=RefuelTracker();tick(t,.1,0)
        self.assertTrue(all(tick(t,1,i) is None for i in [10,11,12,13]))

    def test_nonmonotonic_time_or_sequence_clears_baseline(self):
        for bad in [{'timestamp':0},{'timestamp':-.1},{'sequence_id':0},{'sequence_id':-1}]:
            t=RefuelTracker();tick(t,.1,0)
            self.assertIsNone(tick(t,1,1,**bad))
            self.assertTrue(all(tick(t,1,i) is None for i in [2,3,4,5]))

    def test_confirmation_span_is_bounded(self):
        t=RefuelTracker(confirmation_samples=10,maximum_confirmation_seconds=.3)
        self.assertTrue(all(tick(t,v,i) is None for i,v in enumerate([.1]+[1]*12)))

    def test_refill_rearms_only_after_depletion(self):
        t=RefuelTracker()
        events=[tick(t,v,i) for i,v in enumerate([.1,.8,.8,.8,.79,1,1,1,.5,.9,.9,.9])]
        self.assertEqual([i for i,e in enumerate(events) if e is not None],[3,11])

    def test_invalid_fraction_or_identity_cannot_seed(self):
        for fuel in [float('nan'),float('inf'),-1,2,True,None]:
            t=RefuelTracker();tick(t,.1,0)
            self.assertIsNone(tick(t,fuel,1))
            self.assertTrue(all(tick(t,1,i) is None for i in [2,3,4,5]))
        for bad in [{'episode_id':''},{'stream_id':''},{'timestamp':float('nan')},
                    {'sequence_id':True},{'stream_contiguous':1}]:
            t=RefuelTracker();tick(t,.1,0)
            self.assertIsNone(tick(t,1,1,**bad))
            self.assertTrue(all(tick(t,1,i) is None for i in [2,3,4,5]))

    def test_first_boundary_reading_seeds_without_event(self):
        t=RefuelTracker()
        self.assertIsNone(tick(t,.1,0,stream_contiguous=False))
        self.assertEqual(sum(tick(t,1,i) is not None for i in [1,2,3]),1)

    def test_repeated_boundaries_prevent_confirmation(self):
        t=RefuelTracker()
        self.assertTrue(all(tick(t,v,i,stream_contiguous=i%2==1) is None
                            for i,v in enumerate([.1,1,.1,1,.1,1,.1,1])))

    def test_integer_episode_tuple_stream_and_public_reset(self):
        t=RefuelTracker();identity={'episode_id':0,'stream_id':(1,2,3)}
        events=[tick(t,v,i,**identity) for i,v in enumerate([.1,1,1,1])]
        self.assertEqual(sum(e is not None for e in events),1)
        self.assertEqual(events[-1]['stream_id'],(1,2,3))
        t.reset()
        self.assertTrue(all(tick(t,1,i,**identity) is None for i in [4,5,6,7]))

    def test_measured_empty_to_full_event_needs_no_distance_input(self):
        t=RefuelTracker()
        observations=[estimate(gauge(width)) for width in [0,136,136,136]]
        events=[t.update(o,timestamp=i*.1,sequence_id=i,episode_id=0,stream_id=(0,0,0),
                         state='gameplay',stream_contiguous=i>0) for i,o in enumerate(observations)]
        self.assertEqual(sum(e is not None for e in events),1)
