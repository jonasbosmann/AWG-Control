# AGENTS.md — AWG-Control (CP-FTMW spectrometer lab code)

Read this first. It is the handover from the Claude Code sessions that built
this repo (June–November 2026). It holds the conventions and the hard-won
instrument facts that are not obvious from the code. Deeper notes are listed
under "Where the detail lives" at the end.

## What this project is

Control and bench-measurement code for a chirped-pulse Fourier-transform
microwave (CP-FTMW) spectrometer aimed at 310–370 GHz. It is built by one
researcher in a university lab.

- **AWG**: Tabor Proteus P9482D (2 ch, DUC licensed). Driver: `awg.py`.
- **Scope**: Tektronix MSO64B (12-bit, 4 ch, AUX TRIG IN). Driver: `scope.py`.
- **Spectrum analyser**: Keysight N9010A EXA, ≤32 GHz. Drivers: `specan.py`,
  `specan_gui.py`, `specanlog.py`.
- **Reference**: Wenzel 10 MHz OCXO feeds the scope Ref In and the AWG REF IN.
  `reflock.py` and `check_reference.py` verify the lock.
- **Main GUI**: `gui.py` (Tk), a front end to `awg.send_waveforms()`.

The planned signal chain multiplies the AWG output twice. Self-built ×3 then
×2 stages make 12.91–15.42 GHz. An ACST ×24 AMC then takes it to 310–370 GHz.
**Total frequency and phase multiplication is N = 144.** The receiver is an
ACST MixAMC WR2.8 (×24) with a 730–830 MHz IF into the scope.

## Environment

- Use the conda env **`awg`**: `C:\Users\Admin\anaconda3\envs\awg\python.exe`.
  It has Python 3.11, pyvisa 1.16.1, numpy 2.4, scipy 1.17 and matplotlib.
  The base anaconda `python` on PATH has **no pyvisa**, so nothing that imports
  `awg.py` or `scope.py` runs there.
- `environment.yml` lists the direct dependencies; it is not a full package
  dump. `.vscode/settings.json` selects the `awg` interpreter and pytest for
  the editor.
- The drivers use the system VISA library (`visa32.dll`, from NI-VISA or
  Keysight IO Libraries) through the default `pyvisa.ResourceManager()`, for
  every instrument.
- Tests: `tests/` (14 tests, all offline, no instruments). Run them with
  `C:\Users\Admin\anaconda3\envs\awg\python.exe -m pytest`. 14/14 passed in
  the `awg` env on 2026-11-27.
  - `test_awg_builder.py` pins the `send_waveforms()` sample construction.
    It is bit-identical to the pre-refactor DUC build, which is stored in
    `tests/baseline_build.npz`.
  - `test_phasecycle_*` pins the phase-cycling build and split.
  - `test_chirp_quality_align.py` covers shot alignment.
- Windows 11. Paths contain spaces (`Claude Programming`), so quote them.
- Never commit experimental data. `.gitignore` already excludes `sweeps/`,
  `specan_traces/`, `chirp_captures/`, `x8_chain/measurements/`, `resources/`
  (manuals) and `agent_memory/` (local notes).

## Repo map

| Path | What |
|---|---|
| `awg.py` | Proteus driver. `send_waveforms(specs, mode, timing)` builds both channels into one shared buffer. Also: DUC setup, NCO retune, markers, reference lock, grid snapping. |
| `scope.py` | MSO64B over a LAN raw socket: `get_waveform(fresh=, width=, absolute_time=)`, averaging, reference status. |
| `gui.py` | Main GUI. Blocks: AWG (DUC/Direct mode, per-channel signal), Timing, Phase cycling, Scope, Analysis (FFT), Sweep, Setup. |
| `phasecycle.py` | Splitting K phased cycles per buffer and recombining them. Shared by the GUI and the bench scripts. |
| `sweeplog.py`, `specanlog.py` | One self-describing JSON per sweep or trace. |
| `chirp_bench/` | Chirp-quality metrics (`chirp_quality.py`: linearity, dechirp residual, EVM, matched-filter PSL) and band-scan scripts. |
| `x8_chain/` | Multiplier-chain bench campaign. `config.py` is the single source of truth for pads; see its README. |
| `marker_coherence/`, `ref_drift/` | Saved results of the 2026-10 coherence/averaging and reference-drift measurements. |
| `run_*.py` (root) | One bench measurement per script; each saves JSON (+ PNG). |
| `power_budget.py`, `multiplier_chain.py` | Paper power budgets from datasheet numbers + measured AWG response. |
| `make_*_note.py`, `notestyle.py`, `*.pdf` | Generators for the short technical notes (PDF) in the root. |
| `LABBOOK.md` | Detailed engineering log (numbered entries, SCPI-level detail). Append to it after bench work. |
| `*.xlsx` | Chain design/purchase sheets and the build sheet (`assembly_parts_and_order_2026-10-07.xlsx`). |

## Instrument facts that cost days to find (do not re-derive)

### Proteus AWG (firmware 1.237.0)
- Connect over a TCPIP SOCKET on port 5025; the address is in `awg.py`.
- **Several commands are accepted silently and do nothing.** Never trust a
  missing SCPI error. Read the setting back.
  - `:IQM ONE` and `:IQModulation ONE` are both ignored. Only **`:SOUR:IQM
    ONE`** works, and only when sent **last**, after `:SOUR:INT` and the
    final `:FREQ:RAST`.
  - `:SOUR:INT X8` throws a spurious error 22 but still applies; verify with
    `:SOUR:INT?`.
  - `:VOLT` above **0.55 Vpp** (`:VOLT? MAX`) returns error 204, and the old
    amplitude silently stays in place. Keep RF amplitudes ≤0.5 Vpp. The marker
    level is separate, and 1.0 Vpp is fine there.
  - A marker array that is too short gives a wrong pulse, not an error.
- **Verified DUC per-channel order** (implemented in `_duc_upload_ch`):
  `:INST:CHAN` → `:MODE DUC` → `:SOUR:INT X8` → `:FREQ:RAST 9e9` →
  `:SOUR:IQM ONE` (then read back == ONE) → `:INIT:CONT ON` → upload →
  `:FUNC:MODE:SEGM` → `:VOLT` → `:NCO:SIXD1 ON` → `:NCO:CFR1` → `:OUTP ON`.
  The manual's ordering does not work.
- Operating point: 9 GS/s DAC with X8 interpolation gives 1.125 GS/s complex
  baseband on **both** channels. The comfortable carrier range is up to
  ~3.5–4 GHz, and 2.0–2.5 GHz is flat.
- Segment memory is **global** across channels, so each channel needs its own
  segment number. IQ codes must use the range 1–65535, not 0–65535.
- `:MODE NCO` plays **no** waveform memory, so it cannot upconvert a chirp.
- There is no `:ABORt`. To stop, send `:INIT:CONT OFF` + `:OUTP OFF`.
- **Markers: the manual (Table 8.1, §8.3) is wrong.**
  - Each byte holds two marker points: the low nibble is the first point and
    the high nibble the second.
  - Marker bytes = (`:TRAC:DEF` length) / 4 at every rate.
  - The "high" byte for marker m is `(1<<(m-1)) | (1<<(m+3))`.
  - Markers still play with RF `:OUTP OFF`.
- **External 10 MHz reference:**
  - `*RST` resets `:ROSC` to INT / 100M.
  - `:ROSC:FREQ 10M` must come before `:ROSC:SOUR EXT`.
  - Entering 9 GS/s Direct mode clears the reference.
  - `awg.py` re-asserts the reference after every reset and upload
    (`_ensure_reference_locked`). No lock-status query exists.

### MSO64B scope
- Use LAN only: raw socket `TCPIP::169.254.4.20::4000::SOCKET`. Over USB,
  `ACQuire:STATE RUN` blocked reads for 30 s.
- **Stale-frame trap.** `get_waveform()` with the default `fresh=False`
  returns the *same* frame forever when the trigger stops firing, and reports
  no error. Once this faked a "perfect" coherence of 1.000. **Any averaging,
  coherence or statistics measurement must use `fresh=True`.** That arms one
  acquisition and raises on timeout.
- **`DATa:WIDth` defaults to 1 byte**, which truncates averaged records to
  8 bits; an averaged quiet trace once read RMS 0.000 mV. Use `width=2` for
  any noise, SNR or averaging number.
- The sub-sample trigger position is in `WFMOutpre:XZEro`;
  `absolute_time=True` applies it.
- Trigger the scope on the **AWG marker**, never on the RF or an external
  pulse generator.
  - An input channel has 1.5 ps rms jitter; AUX IN has 40 ps.
  - Use an input channel for multi-GHz baseband work. AUX is fine at the
    ~800 MHz IF.
- Set the timebase reference to External **1 ppm**, not 1000 ppm.

### N9010A EXA
- Connect over USB VISA; `list_resources()` finds it and `specan.py` holds
  the string.
- `:INIT:IMM;*OPC?` **never completes** in MAXH/MINH/AVER trace modes. Use
  continuous sweep + `get_trace()`. `single_sweep()` raises outside WRIT on
  purpose.
- Max RBW is 3 MHz. Larger requests are **clamped silently**, so always use
  the `get_rbw()` readback.
- A pulsed or swept signal needs **MAX HOLD** plus `clear_trace()` between
  measurements. A Normal sweep misses the bursts; the measured error was
  47.8 dB.
- Wait ~0.3 s after changing RBW/span before `:SWE:TIME?`, or you read the
  previous value.

## Coherent averaging rules (bench-confirmed 2026-10-20)

- The DUC NCO free-runs; segment start does not reset it. A carrier repeats
  shot to shot only if it is **(1) a whole number of cycles per buffer and
  (2) representable in the NCO word**, whose quantum is 9e9/2^32 = 2.095 Hz.
  - The usable carrier step is `rate_cx / 2**a`, where `n_total = 2**a * odd`.
  - The default CP-FTMW timing is the bad case: `n_total = 12512` gives a
    **35.2 MHz** step.
  - Helpers: `AWG.coherent_step_hz()`, `buffer_grid_hz()`,
    `snap_duc_carrier()`.
- On the grid, coherence is 0.997–0.999. 100 kHz off the grid, it is
  0.1–0.4, and averaging is then *worse* than a single shot.
- `send_waveforms(coherent=True)` (the default) snaps the carrier and absorbs
  the residual into the baseband. `retune()` and `duc_cw_step()` **cannot**
  compensate. **Re-send instead of retuning when the result will be
  averaged.**
- Only the **carrier** must be on the grid. A transient baseband (a pulse or
  a chirp) can sit anywhere. This is confirmed for CW, a pulse and a chirp,
  with full sqrt(N) SNR gain.
- `:NCO:CFR1 %.0f` (whole Hz) is correct; do not "fix" it to fractional Hz.
- Measure a chirp's sweep from the instantaneous frequency (the derivative
  of the unwrapped phase). Never use a spectral −3 dB contour.
- **Phase cycling through the ×144 chain:** a phase step at the AWG arrives
  multiplied by N. Channel specs take `phase_multiplier` (GUI field
  "Chain xN"). `phases` are post-chain phases; the AWG emits phi/N.
  `info["phases_emitted_rad"]` is what `phasecycle.combine()` needs. This is
  **not yet bench-verified**; the planned test is one doubler, N=2.
- Scope-side averaging (`ACQuire:MODe AVErage`) is the routine route.
  PC-side averaging only makes sense via FastFrame + binary bulk transfer.
  Per-shot transfer rates are still **unmeasured**.

## How the user wants work done (standing rules)

1. **Bench rigor.** One unreplicated measurement is a data point, not a
   conclusion; say "one run suggests X, not yet confirmed" until there is a
   repeat.
   - A coherence or stability number needs its wall-clock span.
   - Evenly spaced repeats can alias, so use irregular spacing with a fixed
     seed.
   - A bin width or resolution limit is not an error bar. Fit the parameter,
     and get the error bar from repeats.
2. **Measure before "fixing" on reasoning alone.** Check whether the fix is
   even measurable.
3. **Every control must be able to fail.** If a check can't distinguish
   broken from working (stale frames, aliasing), it proves nothing.
4. **Bookkeeping is part of the measurement.**
   - Record pads and attenuators in config at the moment they physically
     change (`x8_chain/config.py`).
   - Save RAW instrument levels, and record corrections without applying
     them.
   - Pin calibration runs explicitly; "newest run wins" has already produced
     wrong numbers.
   - Cross-check absolute levels against first principles, e.g. commanded
     Vpp into 50 Ω.
5. **Math as plain text** in code blocks with the substituted numbers, no
   LaTeX. Unicode symbols (Ω, ×, ≈, ±, µ) are fine.
6. Keep planning and architecture decisions with the user. Ask before
   reorganising, deleting, or anything hard to undo.
7. After a bench session, add an entry to `LABBOOK.md` with setup, measured
   numbers, conclusions, warnings and open items. The user also keeps a
   personal dated lab book outside this repo. If asked to write there,
   match its format: folder `YY-MM-DD/` with `YY-MM-DD.txt`, a `Lab: JB`
   header, a dash rule, then terse numbered notes using `->` for conclusions
   and `!!` for warnings.

## Git conventions

- Remote: `origin` = github.com/jonasbosmann/AWG-Control (**public** — no
  prices, quotes, credentials or personal paths in committed files).
- Branch before committing; don't commit straight to `main`. Short imperative
  commit subjects that say what changed and why.
- Tags mark safe rollback points: `pre-gui-rework-2026-10-14`,
  `pre-review-fixes-2026-11-16`.
- **State at handover (2026-11-27):** `main` is current. On 2026-11-27 it
  was fast-forwarded to `review-fixes-2026-11-16`, which brought in two kinds
  of work:
  - 14 commits of July–October bench and feature work (coherent averaging,
    GUI rework, phase cycling), via `mixer-lo-characterization`.
  - 8 commits from the 2026-11-16 code review (LABBOOK 29).

  Both of those branches are fully contained in `main` now. Start new work
  from `main`.

## Open work (priority order as last discussed)

1. Bench-verify phase cycling through a multiplier
   (`phase_multiplier`, N=2 with one doubler).
2. FID capture + N-shot averaging panel in the GUI, which grows out of the
   Phase cycling block. First settle scope-side vs PC-side averaging by
   measurement:
   - time `get_waveform` at 1k/10k/100k points, ASCII vs binary;
   - time scope AVErage of N against N single transfers;
   - test FastFrame on the MSO64B.
3. External trigger from the Quantum Composers delay generator into AWG TRIG 1
   (`:TRIG:TIMer` covers rep-rate tests until then). The scope still triggers
   on the marker.
4. Switch `scope.py` from ASCII to binary transfers (worth doing either way).
5. Segmented-chirp mode: N narrow baseband chirps with the NCO carrier
   stepped per segment (~120 segments per full scan).
6. Build gaps outside the code: the sample region (optical access, windows)
   and an mm-wave detector to measure Tx→Rx coupling before the receiver
   mixer is ever connected. The mixer is damaged at 0 dBm RF, and no switch
   exists at 310–370 GHz.
7. GUI polish backlog: presets save/load, field validation, more waveforms.

## Where the detail lives

- `LABBOOK.md`: chronological engineering log with full numbers.
- `x8_chain/README.md`: the multiplier-chain campaign.
- Root PDFs: the reference-timebase, NCO-grid and phase-cycling notes.
- **`agent_memory/`** (local only, gitignored): the full Claude Code memory
  notes, ~290 KB.
  - They cover the AWG SCPI history, chirp-quality metrics, chain designs and
    part choices, power budgets, receiver design, spur hunts, and averaging
    analysis.
  - They are point-in-time notes, so check them against the code before
    relying on a detail.
  - `agent_memory/MEMORY.md` is the index.
