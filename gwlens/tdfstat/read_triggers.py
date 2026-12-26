import numpy as np
import argparse
import re
import warnings
from pathlib import Path
import h5py
import pandas as pd

_NAME = re.compile(r"^triggers_(\d+)_(\d+)(?:_(.+?))??(?:_([12]))?\.h5$")
_TEMPLATE = ["ra", "dec", "fdot", "m", "n", "s"]
# settings that must agree for two hemisphere files to belong to one search
_RUN_KEYS = ["gtype", "gcenter", "gsizes", "gsteps", "thr", "indir", "grid_file", "usedet"]


def _plain(value):
    """HDF5 attribute value -> plain Python value."""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.ndarray):
        return _plain(value.reshape(-1)[0]) if value.size == 1 else value.tolist()
    if isinstance(value, np.void) and value.dtype.names:
        return {k: _plain(value[k]) for k in value.dtype.names}
    return value.item() if isinstance(value, np.generic) else value


def parse_name(path):
    """(segment, band, label, hemisphere) from a trigger file name, or None."""
    match = _NAME.match(Path(path).name)
    if not match:
        return None
    seg, band, label, hemi = match.groups()
    return int(seg), int(band), label or "", int(hemi) if hemi else 0


class FstatTriggers:
    """Triggers of one gwsearch output file.

    Parameters
    ----------
    path : str or Path
        The triggers_*.h5 file.
    dataset : str
        Name of the trigger dataset (default "triggers").

    Attributes
    ----------
    data : pandas.DataFrame
        One row per trigger: freq [Hz], snr, F, ra [rad], dec [rad],
        fdot [Hz/s], m, n, s.
    segment, band, hemisphere : int
        From the file's "opts" attribute (hemisphere 0 means both).
    opts, sett, attrs : dict
        Search options, search settings and the dataset's attributes.
    """

    def __init__(self, path, dataset="triggers"):
        self.path = Path(path)
        with h5py.File(self.path, "r") as h5:
            if dataset not in h5:
                raise KeyError(f"{self.path}: no dataset {dataset!r}; it has {list(h5)}")
            self.header = {k: _plain(v) for k, v in h5.attrs.items()}
            self.attrs = {k: _plain(v) for k, v in h5[dataset].attrs.items()}
            rows = h5[dataset][()]
        self.opts, self.sett = self.header["opts"], self.header["sett"]
        self.segment = self.opts["seg"]
        self.band = self.opts["band"]
        self.hemisphere = self.opts["hemi"]
        self.data = self._build(rows)

    def _build(self, rows):
        counts = np.array([len(x) for x in rows["ffstat"]], dtype=int)
        if (counts % 2).any():
            raise ValueError(f"{self.path}: ffstat is not a list of (omega, F) pairs")
        flat = np.concatenate(list(rows["ffstat"])) if len(rows) else np.empty(0)
        pairs = flat.astype("f8").reshape(-1, 2)
        fpo, dt, nd = self.sett["fpo"], self.sett["dt"], self.sett["nd"]
        out = {
            "freq": fpo + pairs[:, 0] / (2 * np.pi * dt),
            "snr": np.sqrt(2 * np.clip(pairs[:, 1] - nd, 0, None)),
            "F": pairs[:, 1],
        }
        for col in _TEMPLATE:
            out[col] = np.repeat(rows[col].astype("f8"), counts // 2)
        return pd.DataFrame(out)

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        best = f", max SNR {self.data['snr'].max():.2f}" if len(self) else ""
        return (f"<FstatTriggers segment {self.segment:03d}, band {self.band:04d}, "
                f"hemisphere {self.hemisphere}: {len(self)} triggers{best}>")

    # selection
    @property
    def snr(self):
        """SNR of every trigger, in file order."""
        return self.data["snr"].to_numpy()

    def max_snr(self):
        """The loudest trigger as a pandas Series, or None if the file has none."""
        return None if not len(self) else self.data.loc[self.data["F"].idxmax()]

    def above(self, threshold):
        """All triggers with SNR > threshold, loudest first."""
        return self.data[self.data["snr"] > threshold].sort_values("F", ascending=False)

    def info(self):
        """Print every attribute stored in the file."""
        for title, block in (("file", self.header), ("dataset", self.attrs)):
            print(f"[{title}]")
            for key, value in block.items():
                if isinstance(value, dict):
                    print(f"  {key}:")
                    for k, v in value.items():
                        print(f"    {k:<20} = {v!r}")
                else:
                    print(f"  {key:<22} = {value!r}")

    # plot
    def plot(self, save=None, threshold=None, figsize=(6.5, 7.5)):
        """RA, Dec, SNR and spindown, stacked, against frequency.

        Parameters
        ----------
        save : str or Path, optional
            File to write (png, pdf, svg...).
        threshold : float, optional
            Plot only triggers with SNR above this value.

        Returns
        -------
        fig, axes : the matplotlib figure and its four axes (RA, Dec, SNR, spindown).
        """
        import matplotlib.pyplot as plt

        d = self.data if threshold is None else self.above(threshold)
        if not len(d):
            raise ValueError(f"{self.path}: no triggers to plot")
        d = d.sort_values("F")  # loudest drawn on top
        best = d.iloc[-1]

        # In a narrow search the frequencies differ only in the last digits:
        # show the offset from the loudest trigger instead.
        if np.ptp(d["freq"]) < 0.01:
            x, xbest = (d["freq"] - best["freq"]) * 1e3, 0.0
            xlabel = f"Frequency \u2212 {best['freq']:.6f} Hz (mHz)"
        else:
            x, xbest = d["freq"], best["freq"]
            xlabel = "Frequency (Hz)"
        top = np.abs(d["fdot"]).max()
        power = int(np.floor(np.log10(top))) if top > 0 else 0
        panels = [
            ("ra", 1.0, "RA (rad)"),
            ("dec", 1.0, "Dec (rad)"),
            ("snr", 1.0, r"SNR $\rho$"),
            ("fdot", 10.0 ** -power, rf"Spindown ($10^{{{power}}}$ Hz/s)"),
        ]
        style = {"font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 9.5,
                 "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
                 "axes.spines.top": False, "axes.spines.right": False}
        with plt.rc_context(style):
            fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True, layout="constrained")
            for ax, (col, scale, label) in zip(axes, panels):
                y = d[col] * scale
                ax.scatter(x, y, s=16, color="#3B6FA0", alpha=0.6, linewidths=0,
                           rasterized=len(d) > 5000, label="Trigger")
                ax.scatter(xbest, best[col] * scale, s=130, marker="*", color="#D55E00",
                           edgecolor="black", linewidth=0.6, zorder=5, label="Loudest trigger")
                ax.set_ylabel(label)
                ax.ticklabel_format(useOffset=False)
                ax.margins(x=0.04, y=0.14)
                ax.grid(axis="y", color="0.9", linewidth=0.6)
                ax.set_axisbelow(True)
                if np.ptp(y) < 1e-6 * max(abs(y).max(), 1e-300):  # one value: sensible range
                    ax.set_ylim(y.iloc[0] - 0.1, y.iloc[0] + 0.1)
            axes[-1].set_xlabel(xlabel)
            hemi = f", hemisphere {self.hemisphere}" if self.hemisphere else ""
            axes[0].set_title(f"Segment {self.segment:03d}, band {self.band:04d}{hemi}: "
                              f"{len(d)} triggers, max SNR {best['snr']:.1f}",
                              loc="left", fontsize=11)
            handles, names = axes[0].get_legend_handles_labels()
            fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False)
            fig.align_ylabels(axes)
            if save is not None:
                fig.savefig(save, dpi=200)
        return fig, axes

    #  many segments
    @classmethod
    def max_snr_segments(cls, result_path, band, segments, hemisphere=None, label="",
                         per_hemisphere=False, dataset="triggers"):
        """Loudest trigger of each segment in a result folder.

        Parameters
        ----------
        result_path : str or Path
            Folder holding the triggers_*.h5 files.
        band : int
            Band number.
        segments : (int, int) or iterable of int
            A tuple (first, last), both included, or any other list of segments.
        hemisphere : {None, 1, 2}
            None (default) uses every hemisphere file found.
        label : str
            Output label used in the file names (default none).
        per_hemisphere : bool
            True gives one row per file instead of the louder hemisphere.

        Returns
        -------
        pandas.DataFrame
            One row per segment, NaN where the file holds no triggers.
            Missing segments, unreadable files and hemisphere files that come
            from different searches are reported as warnings.
        """
        folder = Path(result_path)
        if not folder.is_dir():
            raise NotADirectoryError(folder)
        if isinstance(segments, tuple) and len(segments) == 2:
            segments = range(segments[0], segments[1] + 1)
        wanted = {int(s): [] for s in segments}
        for path in sorted(folder.glob("triggers_*.h5")):
            name = parse_name(path)
            if name is None or name[0] not in wanted or name[1] != band or name[2] != label:
                continue
            if hemisphere is None or name[3] == hemisphere:
                wanted[name[0]].append((name[3], path))

        rows, missing = [], []
        columns = ["segment", "hemisphere", "n_triggers", "snr", "F", "freq",
                   "ra", "dec", "fdot", "m", "n", "s", "start_time", "file"]
        for seg, files in wanted.items():
            found, runs = [], []
            for hemi, path in files:
                try:
                    trig = cls(path, dataset=dataset)
                except (OSError, KeyError, ValueError) as err:
                    warnings.warn(f"skipped {path.name}: {err}")
                    continue
                best = trig.max_snr()
                row = dict.fromkeys(columns, np.nan)
                if best is not None:
                    row.update(best.to_dict())
                ifo = trig.header["ifo"]
                start = ifo["start_time"] if isinstance(ifo, dict) else ifo[0][-1]
                row.update(segment=seg, hemisphere=hemi, n_triggers=len(trig),
                           start_time=start, file=path.name)
                found.append(row)
                runs.append({k: trig.opts.get(k) for k in _RUN_KEYS})
            if not found:
                missing.append(seg)
                continue
            differ = [k for k in _RUN_KEYS if any(r[k] != runs[0][k] for r in runs)]
            if differ:
                warnings.warn(f"segment {seg:03d}: the hemisphere files come from different "
                              f"searches (they differ in {', '.join(differ)}); one may be left "
                              f"over from an earlier run")
            if not per_hemisphere:
                found = [max(found, key=lambda r: -1 if np.isnan(r["F"]) else r["F"])]
            rows += found
        if missing:
            warnings.warn(f"no readable file for segments {missing} (band {band}) in {folder}")
        return pd.DataFrame(rows, columns=columns)


def main():
    p = argparse.ArgumentParser(description="Read gwsearch trigger files.")
    p.add_argument("path", help="a trigger file, or a result folder with --band and --segments")
    p.add_argument("--threshold", type=float, help="list all triggers with SNR above this")
    p.add_argument("--plot", metavar="FILE", help="save the stacked RA, Dec, SNR, spindown plot")
    p.add_argument("--info", action="store_true", help="print every attribute in the file")
    p.add_argument("--band", type=int)
    p.add_argument("--segments", type=int, nargs=2, metavar=("FIRST", "LAST"))
    p.add_argument("--hemisphere", type=int, choices=(1, 2))
    p.add_argument("--label", default="")
    p.add_argument("--csv", metavar="FILE", help="save the printed table")
    a = p.parse_args()

    if Path(a.path).is_dir():
        if a.band is None or a.segments is None:
            p.error("a result folder needs --band and --segments")
        table = FstatTriggers.max_snr_segments(a.path, a.band, tuple(a.segments),
                                               hemisphere=a.hemisphere, label=a.label)
    else:
        trig = FstatTriggers(a.path)
        print(trig)
        if a.info:
            trig.info()
        if a.threshold is not None:
            table = trig.above(a.threshold)
        else:
            table = trig.data.nlargest(1, "F")
        if a.plot:
            import matplotlib
            matplotlib.use("Agg")
            trig.plot(a.plot, threshold=a.threshold)
            print(f"plot saved to {a.plot}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.9g}"))
    if a.csv:
        table.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()