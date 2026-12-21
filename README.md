# MGF Explorer

A comprehensive GUI tool for exploring and editing MGF (Mascot Generic Format) files containing mass spectrometry data.

## Features

- **MGF File Parsing**: Parse MGF files with all content between "BEGIN IONS" and "END IONS" as MS/MS spectra
- **Metadata Management**: 
  - Parse key=value metadata to dictionaries
  - Handle duplicate keys with automatic numbering (_1, _2, etc.)
  - Edit and rename metadata keys
  - Apply changes across multiple spectra
- **Ion Data Visualization**:
  - Parse ion data as 2D numpy arrays (m/z, intensity)
  - Display spectra as stick charts with m/z on x-axis
  - View multiple spectra simultaneously
  - **Combined spectrum plot** with fragment matching and natural sorting
  - Popup windows for detailed spectrum analysis
- **Interactive GUI**:
  - Tree view for spectrum selection and grouping
  - Metadata editor with unique value tracking
  - Table view for ion data
  - Real-time spectrum visualization

## Installation

This project uses `uv` for dependency management. Make sure you have `uv` installed.

1. Clone or download this repository
2. Navigate to the project directory
3. Install dependencies:
```bash
uv sync
```

## Usage

### Running the Application

```bash
uv run msmsexplorer
```

### Using the GUI

1. **Open an MGF File**: Use File → Open MGF File... or Ctrl+O
2. **Select Spectra**: 
   - Use the tree view on the left to select one or more spectra
   - Enable grouping options to organize spectra by metadata fields
3. **Filter Spectra**:
   - Use the filter box to search through spectra
   - Default: searches all metadata fields (e.g., `positive`)
   - `$$ key: value` - search only specific key for exact match (e.g., `$$ IONMODE: Positive`)
   - `$$$ key: regex` - search only specific key using regex (e.g., `$$$ CHARGE: ^[12]\+`)
   - **MassQL tab**: filter by peaks with a subset of the [Mass Spec Query Language](https://mwang87.github.io/MassQueryLanguage_Documentation/),
     e.g. `MS2PROD=91.0542:TOLERANCEPPM=10 AND NOT MS2NL=formula(H2O)`. Supports fragment presence/absence,
     neutral losses from the precursor (`MS2NL`) and between fragments (`MS2DELTA` or variable `X`),
     tolerances, intensity qualifiers, `AND`/`OR`/`NOT` and brackets. A reference and examples are shown in the tab;
     press *Apply* to show only matching spectra (combined with the simple filter using AND)
4. **Edit Metadata**:
   - View and edit metadata in the center panel
   - Rename keys or update values
   - Changes apply to all selected spectra
5. **View Data**:
   - Ion data tables appear in the bottom-left
   - Spectrum visualization in the bottom-right
   - Stick charts show m/z vs intensity
   - **Combined Plot Mode**: View fragment matching across multiple spectra
   - **Popup Windows**: Create separate windows for detailed spectrum analysis

### Key Components

#### Left Panel - Spectrum Tree View
- Lists all spectra in the MGF file
- Advanced filtering: search all fields, specific keys, or use regex patterns
- Grouping checkboxes to organize by metadata fields
- Multi-select support for batch operations

#### Center Panel - Metadata Editor
- Shows metadata keys and values for selected spectra
- Edit values directly or rename keys
- Shows unique values across all spectra for each key

#### Bottom-Left Panel - Ion Data Tables
- Tabbed interface showing ion data for each selected spectrum
- m/z and intensity values in table format

#### Bottom-Right Panel - Spectrum Visualization
- Stick chart visualization of selected spectra
- Automatic scaling and multiple spectrum support
- **Fragment m/z labels**: Hover over a fragment to show its m/z value; left-click to pin the label until a different spectrum selection is shown
- **Settings popup (right-click)**: Opens a small popup at the cursor (closes when clicking anywhere outside it or pressing Escape) with the Y-axis scale (`Intensity`, `Relative to maximum`, or `Relative to sum`, applied before the transform), the plot navigation controls (Home, Back, Forward, Pan, Zoom, Subplots, Save; the active pan/zoom mode is shown in the header), the intensity transform (`linear`, `sqrt`, or `log2`, default `linear`), Show Combined Plot, PPM tolerance (default: 20 PPM), Top N fragments (default: 15), and Create Popup
- **Pan and zoom with CTRL**: Hold CTRL, then drag with the left mouse button to pan. Drag with the right mouse button to zoom around the click position: left/right zooms the x-axis and up/down zooms the y-axis (right and up zoom in, left and down zoom out)
- **Combined Plot Mode**: 
  - Fragment matching with configurable PPM tolerance
  - Natural sorting of spectrum names on x-axis
  - Color-coded fragment lines connecting spectra
- **Popup Windows**: Create separate analysis windows with full functionality (via the settings popup)
- **Pan, Zoom, and Reset**: Press and hold the CTRL key and  the mouse button at the same time. Then move the mouse to pan (left) and zoom (right) as described above. To reset the view, hold the CTRL key and double-click onto the plot.
- **Visualization of pattern**: Highlights user-defined recurring fragment patterns defined in the properties. 

### SIRIUS Annotation
The **SIRIUS** menu runs SIRIUS 6.5.4 on the selected or all spectra (*Annotate spectra with SIRIUS...*):
- Sum formulas of precursor and MS/MS, fragment annotation with sum formulas, CANOPUS compound classes and CSI:FingerID structures
- SIRIUS is downloaded on first use into `~/.msmsexplorer/sirius`; CANOPUS and CSI:FingerID require a SIRIUS account (login is stored by SIRIUS)
- Precursor m/z, ion mode and adduct are read from the metadata (`PEPMASS`/`PRECURSOR_MZ`, `CHARGE`/`IONMODE`, `ADDUCT`/`PRECURSOR_TYPE`)
- Results are written to the metadata fields `SIRIUS_FORMULA`, `SIRIUS_ADDUCT` and the JSON fields `SIRIUS_FORMULA_TOP1/TOP15`, `SIRIUS_STRUCTURE_TOP1/TOP15`, `SIRIUS_CANOPUS_TOP1/TOP15`
- *Compare SIRIUS results with reported data...* compares, for all spectra with SIRIUS results, the reported sum formula and SMILES (fields selectable) with SIRIUS: rank 1 formula match, formula predicted at any rank, structure top-1, and top-3/10/15 (InChIKey first block); the popup table can be exported to CSV

## Example Data

The `example/sirius_pos.mgf` file contains sample mass spectrometry data for testing the application.

## Technical Details

### MGF File Format Support

The parser handles:
- Standard BEGIN IONS / END IONS blocks
- Key=value metadata parsing
- Numeric ion data (m/z intensity pairs)
- Automatic duplicate key handling
- Robust error handling for malformed data

### Data Structures

- **Spectrum Class**: Represents individual MS/MS spectra
  - `spectrum_id`: Unique identifier
  - `metadata`: Dictionary of key-value pairs
  - `ions`: 2D numpy array [m/z, intensity]

- **MGFParser Class**: Handles file parsing and data management
  - File parsing and validation
  - Metadata key management
  - Batch operations across spectra

### Dependencies

- **numpy**: Numerical data handling
- **matplotlib**: Spectrum visualization
- **tkinter**: GUI framework (built-in with Python)

## Development

### Project Structure

```
src/
├── msmsexplorer/
│   ├── __init__.py
│   ├── main.py           # Entry point
│   ├── app.py            # Main application window
│   ├── mgf_parser.py     # MGF file parsing logic
│   └── gui_components.py # GUI components
example/
└── sirius_pos.mgf        # Sample data file
```

### Running Tests

```bash
uv run python quick_test.py
```

## License

This project is open source. See the license file for details.
