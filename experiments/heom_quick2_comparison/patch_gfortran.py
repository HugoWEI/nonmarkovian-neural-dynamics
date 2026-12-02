"""Portability patches so HEOM-QUICK2 (written for ifort) compiles with gfortran.
None of these touch numerics: I/O form, format widths, logical comparison
operators, type-spec spelling, include paths, and a plain-loop dnrm2.
Usage: python3 -I patch_gfortran.py SRC_DIR
"""
import re, sys, pathlib

src = pathlib.Path(sys.argv[1])
n = 0
for f in src.rglob("*.f90"):
    if "obsolete" in f.parts:
        continue
    t = f.read_text(errors="replace")
    o = t
    # ifort form='binary' == stream I/O without record markers
    t = t.replace("form='binary'", "form='unformatted', access='stream'")
    t = re.sub(r"(access='stream'[^)\n]*?),\s*access='sequential'", r"\1", t)
    # I-edit descriptor without width (ifort extension) -> i0
    t = re.sub(r'(",\s*)i(\s*[,)])', r'\1i0\2', t)
    # logical compared with .ne./.eq.
    t = re.sub(r"\b(ltmp\d|la)\s*\.ne\.", r"\1 .neqv.", t)
    t = re.sub(r"\.eq\.\s*\.true\.", ".eqv. .true.", t)
    # select-type type specs
    t = t.replace("type is (real*8)", "type is (real(8))")
    t = t.replace("type is (complex*16)", "type is (complex(8))")
    t = t.replace("type is (complex*8)", "type is (complex(4))")
    # include paths relative to the source dir
    t = t.replace("include './include/", "include '../include/")
    # ifort lets stdin be re-OPENed; gfortran does not (stdin stays rewindable when redirected from a file)
    t = t.replace("\nopen(5, status='unknown')", "\n!open(5, status='unknown')")
    if t != o:
        f.write_text(t); n += 1

(src / "tfqmr_double" / "dnrm2_long.f90").write_text(
    """      double precision function dnrm2_long(n, dx, incx)
      integer*8 n, i
      integer incx
      double precision dx(*), s
      s = 0.d0
      if (n .le. 0 .or. incx .le. 0) then
         dnrm2_long = 0.d0
         return
      end if
      do i = 1, n*incx, incx
         s = s + dx(i)*dx(i)
      end do
      dnrm2_long = dsqrt(s)
      end function dnrm2_long
""")
# stale ifort .mod files shipped in the repo shadow gfortran's
for m in list(src.rglob("*.mod")):
    if "objmod" not in m.parts:
        m.rename(m.with_suffix(".mod.ifort"))
print(f"patched {n} files + dnrm2_long")
