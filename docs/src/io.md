# Reading spectra from files

spectrum_utils does not include IO functionality to read spectra from mass spectrometry data files.
Instead, you can use one of several excellent libraries to read peak files, and then create an `MsmsSpectrum` object from the peaks and metadata that they return.

An `MsmsSpectrum` needs an identifier, the precursor _m_/_z_ and charge, and the fragment _m_/_z_ and intensity arrays.
The retention time is optional.

Below are short examples for some popular libraries.
Each example builds a list of `MsmsSpectrum` objects from all MS/MS spectra in a file.

## Pyteomics

[Pyteomics](https://pyteomics.readthedocs.io/) reads many open formats, including MGF, mzML, and mzXML.
Each spectrum is returned as a dictionary, with the peaks in the `"m/z array"` and `"intensity array"` entries.

### MGF

In MGF files, the precursor information is stored in the `"params"` dictionary of each spectrum.
Pyteomics parses `PEPMASS` into a tuple of (_m_/_z_, intensity) and `CHARGE` into a list of charges.

```python
import numpy as np
import pyteomics.mgf
import spectrum_utils.spectrum as sus


spectra = []
# use_index=False reads the spectra in order; the default indexed reader
# skips spectra without a TITLE.
with pyteomics.mgf.read("spectra.mgf", use_index=False) as reader:
    for i, spectrum_dict in enumerate(reader):
        params = spectrum_dict["params"]
        # The charge is missing for some spectra; use 0 for unknown.
        charge = params.get("charge")
        spectra.append(
            sus.MsmsSpectrum(
                # Use the spectrum index if the TITLE is missing.
                identifier=params.get("title", str(i)),
                precursor_mz=params["pepmass"][0],
                precursor_charge=int(charge[0]) if charge else 0,
                mz=spectrum_dict["m/z array"],
                intensity=spectrum_dict["intensity array"],
                retention_time=float(params.get("rtinseconds", np.nan)),
            )
        )
```

### mzML

mzML files contain MS1 and MS/MS spectra, so we only keep spectra with MS level 2.
The precursor information is nested within the `"precursorList"` of each spectrum.

```python
import numpy as np
import pyteomics.mzml
import spectrum_utils.spectrum as sus


spectra = []
with pyteomics.mzml.read("spectra.mzML") as reader:
    for spectrum_dict in reader:
        if spectrum_dict["ms level"] != 2:
            continue
        precursor = spectrum_dict["precursorList"]["precursor"][0]
        selected_ion = precursor["selectedIonList"]["selectedIon"][0]
        # The scan start time is optional in mzML.
        scan = spectrum_dict["scanList"]["scan"][0]
        retention_time = scan.get("scan start time", np.nan)
        # mzML files usually store the retention time in minutes.
        if getattr(retention_time, "unit_info", None) == "minute":
            retention_time = retention_time * 60
        spectra.append(
            sus.MsmsSpectrum(
                identifier=spectrum_dict["id"],
                precursor_mz=selected_ion["selected ion m/z"],
                precursor_charge=int(selected_ion.get("charge state", 0)),
                mz=spectrum_dict["m/z array"],
                intensity=spectrum_dict["intensity array"],
                retention_time=float(retention_time),
            )
        )
```

The same approach works for mzXML files with `pyteomics.mzxml`, although the dictionary keys are different.

## pyOpenMS

[pyOpenMS](https://pyopenms.readthedocs.io/) provides Python bindings to the [OpenMS](https://openms.de/) C++ library.
It loads all spectra of a file into an `MSExperiment`, and reports retention times in seconds.

```python
import pyopenms as oms
import spectrum_utils.spectrum as sus


experiment = oms.MSExperiment()
oms.MzMLFile().load("spectra.mzML", experiment)

spectra = []
for spectrum in experiment:
    if spectrum.getMSLevel() != 2:
        continue
    precursor = spectrum.getPrecursors()[0]
    mz, intensity = spectrum.get_peaks()
    spectra.append(
        sus.MsmsSpectrum(
            identifier=spectrum.getNativeID(),
            precursor_mz=precursor.getMZ(),
            precursor_charge=precursor.getCharge(),
            mz=mz,
            intensity=intensity,
            retention_time=spectrum.getRT(),
        )
    )
```

## matchms

[matchms](https://matchms.readthedocs.io/) reads MGF, MSP, mzML, mzXML, JSON, and other formats, and harmonizes the metadata of each spectrum.
The peaks of a matchms `Spectrum` are available as `spectrum.peaks.mz` and `spectrum.peaks.intensities`, and the metadata through `spectrum.get()`.

```python
import numpy as np
import spectrum_utils.spectrum as sus
from matchms.importing import load_spectra


spectra = []
for i, spectrum in enumerate(load_spectra("spectra.mgf")):
    retention_time = spectrum.get("retention_time")
    spectra.append(
        sus.MsmsSpectrum(
            identifier=spectrum.get("title", str(i)),
            precursor_mz=spectrum.get("precursor_mz"),
            precursor_charge=spectrum.get("charge") or 0,
            mz=spectrum.peaks.mz,
            intensity=spectrum.peaks.intensities,
            retention_time=(
                retention_time if retention_time is not None else np.nan
            ),
        )
    )
```

## Notes

- A precursor charge of 0 indicates that the charge is unknown.
  Some processing steps use the precursor charge: `remove_precursor_peak` only removes precursor peaks for positive charges, and `annotate_proforma` considers fragment ions up to one charge below the precursor charge (and at least 1) by default.
  Set the charge whenever your file provides it.
- spectrum_utils does not enforce a unit for the retention time.
  The examples above use seconds, so that spectra read with different libraries can be compared directly.
- Keep the identifiers unique and interpretable.
  If your data is publicly available, consider using a [Universal Spectrum Identifier (USI)](https://www.psidev.info/usi).
