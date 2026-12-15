"""
Monkey-patch for c3d.Reader.point_labels to strip any namespace prefix
(everything before ':') from marker labels.

CMU C3D files often have namespace prefixes like 'TakeoMonday:RFWT' or
'rory6:RFWT'. The myoleg_hybrid_env.get_gait_data() function appears
to handle 'TakeoMonday:' but not other prefixes. Stripping the prefix
universally at the c3d.Reader level makes all clips look identical to
downstream consumers.

USAGE: import FIRST, before any code that calls c3d.Reader(...) or
that imports modules that internally use c3d.

    import c3d_patch_lax           # noqa: F401 - skip analog assertion
    import c3d_patch_strip_prefix  # noqa: F401 - strip namespace prefix
    import c3d
    r = c3d.Reader(open('09_01.c3d', 'rb'))
    print(r.point_labels[0])  # 'LFHD' instead of 'rory6:LFHD'

This patch is idempotent: importing twice is a no-op.
"""
import c3d
import warnings

_PATCH_FLAG = '_strip_prefix_patched'


def _strip_prefix(lbl):
    if isinstance(lbl, str) and ':' in lbl:
        return lbl.split(':', 1)[-1].strip()
    return lbl


if not getattr(c3d.Reader, _PATCH_FLAG, False):
    orig = c3d.Reader.point_labels
    if isinstance(orig, property):
        orig_fget = orig.fget
        def _stripped_point_labels(self):
            return [_strip_prefix(lbl) for lbl in orig_fget(self)]
        c3d.Reader.point_labels = property(_stripped_point_labels)
        setattr(c3d.Reader, _PATCH_FLAG, True)
        warnings.warn(
            '[c3d_patch_strip_prefix] patched c3d.Reader.point_labels '
            "as a property (strips 'X:' namespace prefix from labels)",
            stacklevel=2,
        )
    elif callable(orig):
        def _stripped_point_labels(self):
            return [_strip_prefix(lbl) for lbl in orig(self)]
        c3d.Reader.point_labels = _stripped_point_labels
        setattr(c3d.Reader, _PATCH_FLAG, True)
        warnings.warn(
            '[c3d_patch_strip_prefix] patched c3d.Reader.point_labels '
            "as a method (strips 'X:' namespace prefix from labels)",
            stacklevel=2,
        )
    else:
        warnings.warn(
            '[c3d_patch_strip_prefix] could NOT patch c3d.Reader.point_labels: '
            f'unexpected type {type(orig).__name__}. Marker lookup may still fail.',
            stacklevel=2,
        )
