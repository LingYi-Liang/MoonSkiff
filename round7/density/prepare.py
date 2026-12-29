"""Specialize only the synthetic request generator and reference geometry."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / ".build"


def replace(src, old, new, times=1):
    if src.count(old) != times:
        raise ValueError(f"unexpected fixture at {old}")
    return src.replace(old, new)


def main():
    for m in (8, 16, 64):
        out = BUILD / "r7" / f"m{m}"
        out.mkdir(exist_ok=True)
        common = (BUILD / "r6/primitives.cuh").read_text()
        common = replace(common, "M = 32,", f"M = {m},")
        common = replace(common, "K == P*M", "K%M == 0")
        (out / "primitives.cuh").write_bytes(common.encode())
        src = (BUILD / "r7/runner.cuh").read_text()
        src = replace(
            src, "using Map = array<int,M>;", "using Map = array<int,M>;\nconstexpr int Gap = K/M;"
        )
        for x, y in [
            ("(i%M)*P]", "(i%M)*Gap]"),
            ("dest[i]*P+group", "dest[i]*Gap+group"),
            ("ix[i]*P+(group%P)", "ix[i]*Gap+(group%Gap)"),
            ("*K+P*i;", "*K+Gap*i;"),
            ("j<P;j++) logical", "j<Gap;j++) logical"),
            ("Ring+i*(P-1)", "Ring+i*(Gap-1)"),
            ("touches M pages", "touches M stripes"),
        ]:
            src = replace(src, x, y)
        src = replace(src, "r*M+k/P", "r*M+k/Gap")
        src = replace(src, "r*K+k/P", "r*K+k/Gap")
        (out / "runner.cuh").write_bytes(src.encode())


if __name__ == "__main__":
    main()
