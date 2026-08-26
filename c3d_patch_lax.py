"""
Monkey-patch for the `c3d` Python library to tolerate the
inconsistent analog metadata commonly found in CMU mocap C3D files
(e.g. 09_01.c3d where header.analog_per_frame=1 disagrees with
parameter-block ratio 600/120=5).

USAGE: import this module FIRST, before any other code that does
    c3d.Reader(...)

    import c3d_patch_lax  # noqa: F401
    import c3d
    r = c3d.Reader(open('09_01.c3d', 'rb'))   # now works

The env (MyoLegMuscleEnv*) only uses point data (joint markers); the
analog stream is irrelevant for our purposes. This patch silently
swallows the analog-related AssertionError raised by
c3d.Reader._check_metadata.

If you ever need analog data, do NOT use this patch.
"""
import c3d
import warnings

_orig_check_metadata = c3d.Reader._check_metadata

def _lax_check_metadata(self):
    try:
        _orig_check_metadata(self)
    except AssertionError as e:
        msg = str(e).lower()
        if 'analog' in msg:
            warnings.warn(
                f'[c3d_patch_lax] ignoring inconsistent analog metadata: {e}',
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            raise

c3d.Reader._check_metadata = _lax_check_metadata
