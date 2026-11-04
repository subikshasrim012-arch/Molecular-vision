
import streamlit as st
import requests
import pandas as pd
import py3Dmol
import streamlit.components.v1 as components

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem import Draw, AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from io import BytesIO

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Mole Vision",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Mole Vision")
st.subheader("By Subiksha Sri")
st.write("Chemistry Virtual Lab and Molecular Analysis System")

st.markdown("---")

# ---------------- FUNCTIONS ----------------

def get_molecule(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except Exception:
        return None


def get_properties(mol):
    return {
        "Molecular Weight": round(Descriptors.MolWt(mol), 2),
        "LogP": round(Descriptors.MolLogP(mol), 2),
        "TPSA": round(Descriptors.TPSA(mol), 2),
        "H-Bond Donors": Lipinski.NumHDonors(mol),
        "H-Bond Acceptors": Lipinski.NumHAcceptors(mol),
        "Rotatable Bonds": Lipinski.NumRotatableBonds(mol),
        "Number of Atoms": mol.GetNumAtoms(),
        "Number of Bonds": mol.GetNumBonds(),
        "Molecular Formula": rdMolDescriptors.CalcMolFormula(mol)
    }


def draw_2d(mol, style):
    copy = Chem.Mol(mol)

    if style == "Colored atoms":
        drawer = rdMolDraw2D.MolDraw2DCairo(700, 450)
        options = drawer.drawOptions()
        options.useBWAtomPalette = False
        drawer.DrawMolecule(copy)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()

    return Draw.MolToImage(
        copy,
        size=(700, 450),
        kekulize=True
    )


def show_3d(mol):
    mol3d = Chem.AddHs(Chem.Mol(mol))
    result = AllChem.EmbedMolecule(mol3d, randomSeed=42)

    if result != 0:
        return None

    AllChem.MMFFOptimizeMolecule(mol3d)

    block = Chem.MolToMolBlock(mol3d)

    viewer = py3Dmol.view(width=750, height=450)
    viewer.addModel(block, "mol")
    viewer.setStyle({"stick": {}})
    viewer.zoomTo()

    return viewer


def resolve_compound_name(name):
    """Convert a compound name to a PubChem SMILES."""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
        f"compound/name/{requests.utils.quote(name)}/property/CanonicalSMILES/JSON"
    )

    response = requests.get(url, timeout=15)
    response.raise_for_status()

    data = response.json()
    return data["PropertyTable"]["Properties"][0]["ConnectivitySMILES"]


def check_drug_status(smiles):
    """
    Check for an exact canonical SMILES match in ChEMBL
    with maximum clinical development phase 4.
    """
    mol = get_molecule(smiles)

    if mol is None:
        return "Invalid structure", "Please enter valid SMILES."

    canonical = Chem.MolToSmiles(mol, canonical=True)

    url = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"

    try:
        response = requests.get(
            url,
            params={
                "molecule_structures__canonical_smiles": canonical,
                "max_phase": 4,
                "limit": 10
            },
            timeout=20
        )
        response.raise_for_status()

        molecules = response.json().get("molecules", [])

        for item in molecules:
            if item.get("max_phase") == 4:
                return (
                    "Known approved-drug match",
                    item.get("pref_name") or
                    item.get("molecule_chembl_id", "Known drug")
                )

        return (
            "Not confirmed as an approved drug",
            "No exact approved-drug match was found. "
            "This does not prove that the compound is not a drug."
        )

    except requests.RequestException:
        return (
            "Unable to verify",
            "Drug database is currently unavailable. Try again later."
        )


def make_report(name, smiles, properties):
    report = f"""
MOLE VISION - MOLECULAR REPORT
Developed by Subiksha Sri

Compound: {name}
SMILES: {smiles}

MOLECULAR PROPERTIES
--------------------
"""

    for key, value in properties.items():
        report += f"{key}: {value}\n"

    return report


# ---------------- SIDEBAR ----------------

st.sidebar.title("🧪 Mole Vision")

page = st.sidebar.radio(
    "Select Feature",
    [
        "Home",
        "SMILES Input",
        "Structure Validation",
        "2D Structure",
        "3D Structure",
        "Visualization Styles",
        "Molecular Properties",
        "Drug Detector",
        "Compare Molecules",
        "Download Report",
        "Assessment"
    ]
)

# ---------------- HOME ----------------

if page == "Home":

    st.header("Welcome to Mole Vision!")

    st.write(
        "Explore chemical compounds, understand molecular "
        "structures and calculate molecular properties."
    )

    st.subheader("What can students do?")

    features = [
        "Enter any SMILES notation",
        "Validate molecular structures",
        "Generate 2D structures",
        "Generate interactive 3D structures",
        "Select different molecular visualization styles",
        "Calculate complete molecular properties",
        "Download molecular reports",
        "Compare multiple molecules",
        "Complete an assessment",
        "Identify known approved drugs or unconfirmed compounds"
    ]

    for feature in features:
        st.success("✔ " + feature)

    st.subheader("Example Molecules")

    examples = {
        "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "Paracetamol": "CC(=O)NC1=CC=C(O)C=C1",
        "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
        "Glucose": "C(C1C(C(C(C(O1)O)O)O)O)O",
        "Benzene": "C1=CC=CC=C1"
    }

    st.table(
        pd.DataFrame(
            list(examples.items()),
            columns=["Compound", "SMILES"]
        )
    )

# ---------------- SMILES INPUT ----------------

elif page == "SMILES Input":

    st.header("Enter SMILES Notation")

    name = st.text_input("Compound Name")
    smiles = st.text_area("Enter SMILES")

    if st.button("Submit SMILES"):
        mol = get_molecule(smiles)

        if mol:
            st.success("SMILES entered successfully!")
            st.code(Chem.MolToSmiles(mol))
        else:
            st.error("Invalid SMILES notation.")

# ---------------- VALIDATION ----------------

elif page == "Structure Validation":

    st.header("Validate Molecular Structure")

    smiles = st.text_input("Enter SMILES")

    if st.button("Validate Structure"):

        mol = get_molecule(smiles)

        if mol:
            st.success("Valid molecular structure!")
            st.write("Canonical SMILES:")
            st.code(Chem.MolToSmiles(mol))
        else:
            st.error("Invalid molecular structure!")

# ---------------- 2D STRUCTURE ----------------

elif page == "2D Structure":

    st.header("Generate 2D Structure")

    smiles = st.text_input("Enter SMILES")

    if st.button("Generate 2D"):

        mol = get_molecule(smiles)

        if mol:
            st.image(Draw.MolToImage(mol, size=(700, 450)))
            st.success("2D structure generated!")
        else:
            st.error("Invalid SMILES!")

# ---------------- 3D STRUCTURE ----------------

elif page == "3D Structure":

    st.header("Interactive 3D Molecular Structure")

    smiles = st.text_input("Enter SMILES")

    if st.button("Generate 3D"):

        mol = get_molecule(smiles)

        if mol:

            viewer = show_3d(mol)

            if viewer:
                components.html(
                    viewer._make_html(),
                    height=500
                )
                st.success("3D structure generated!")
            else:
                st.error("Unable to generate 3D coordinates.")

        else:
            st.error("Invalid SMILES!")

# ---------------- VISUALIZATION STYLES ----------------

elif page == "Visualization Styles":

    st.header("Molecular Visualization Styles")

    smiles = st.text_input("Enter SMILES")

    style = st.selectbox(
        "Choose Visualization Style",
        ["Colored atoms", "Ball and Stick", "Stick", "Sphere"]
    )

    if st.button("Visualize"):

        mol = get_molecule(smiles)

        if mol:

            if style == "Colored atoms":
                st.image(Draw.MolToImage(mol, size=(700, 450)))

            else:
                viewer = show_3d(mol)

                if viewer:
                    if style == "Ball and Stick":
                        viewer.setStyle(
                            {"sphere": {"scale": 0.3},
                             "stick": {"radius": 0.15}}
                        )

                    elif style == "Stick":
                        viewer.setStyle({"stick": {}})

                    elif style == "Sphere":
                        viewer.setStyle({"sphere": {"scale": 0.7}})

                    viewer.zoomTo()

                    components.html(
                        viewer._make_html(),
                        height=500
                    )
                else:
                    st.error("3D generation failed.")

        else:
            st.error("Invalid SMILES!")

# ---------------- MOLECULAR PROPERTIES ----------------

elif page == "Molecular Properties":

    st.header("Calculate Molecular Properties")

    smiles = st.text_input("Enter SMILES")

    if st.button("Calculate Properties"):

        mol = get_molecule(smiles)

        if mol:

            properties = get_properties(mol)

            st.subheader("Molecular Properties")

            st.table(
                pd.DataFrame(
                    list(properties.items()),
                    columns=["Property", "Value"]
                )
            )

        else:
            st.error("Invalid SMILES!")

# ---------------- DRUG DETECTOR ----------------

elif page == "Drug Detector":

    st.header("💊 Drug or Non-Drug Detector")

    st.write(
        "Enter a compound name or its SMILES notation "
        "to check for a known approved-drug match."
    )

    search_type = st.radio(
        "Input type",
        ["Compound Name", "SMILES"]
    )

    if search_type == "Compound Name":
        compound = st.text_input("Enter compound name")
    else:
        compound = st.text_input("Enter compound SMILES")

    if st.button("Check Drug Status"):

        if not compound.strip():
            st.warning("Please enter a compound.")
        else:
            try:
                if search_type == "Compound Name":
                    smiles = resolve_compound_name(compound)
                    st.write("Retrieved SMILES:")
                    st.code(smiles)
                else:
                    smiles = compound

                mol = get_molecule(smiles)

                if mol is None:
                    st.error("Invalid compound or SMILES.")
                else:
                    status, details = check_drug_status(smiles)

                    if status == "Known approved-drug match":
                        st.success("💊 " + status)
                    elif status == "Not confirmed as an approved drug":
                        st.warning("⚠️ " + status)
                    else:
                        st.info(status)

                    st.write(details)

            except (requests.RequestException, KeyError, ValueError):
                st.error(
                    "Could not identify the compound. "
                    "Check its name or try its SMILES."
                )

# ---------------- COMPARE MOLECULES ----------------

elif page == "Compare Molecules":

    st.header("Compare Multiple Molecules")

    st.write("Enter one SMILES notation per line.")

    smiles_input = st.text_area(
        "Molecule SMILES",
        placeholder="CCO\nCC(=O)O\nC1=CC=CC=C1"
    )

    if st.button("Compare"):

        smiles_list = [
            x.strip()
            for x in smiles_input.splitlines()
            if x.strip()
        ]

        results = []

        for i, smiles in enumerate(smiles_list):

            mol = get_molecule(smiles)

            if mol:
                properties = get_properties(mol)
                properties["Molecule"] = f"Molecule {i+1}"
                results.append(properties)
            else:
                st.warning(f"Invalid SMILES: {smiles}")

        if results:
            st.dataframe(
                pd.DataFrame(results).set_index("Molecule"),
                use_container_width=True
            )

# ---------------- DOWNLOAD REPORT ----------------

elif page == "Download Report":

    st.header("Download Molecular Report")

    name = st.text_input("Compound Name")
    smiles = st.text_input("Enter SMILES")

    if st.button("Generate Report"):

        mol = get_molecule(smiles)

        if mol:

            properties = get_properties(mol)

            report = make_report(name, smiles, properties)

            st.text(report)

            st.download_button(
                "📥 Download Report",
                data=report,
                file_name="molecular_report.txt",
                mime="text/plain"
            )

            sdf = Chem.MolToMolBlock(mol)

            st.download_button(
                "Download Molecular Structure (SDF)",
                data=sdf,
                file_name="molecule.sdf",
                mime="chemical/x-mdl-molfile"
            )

        else:
            st.error("Invalid SMILES!")

# ---------------- ASSESSMENT ----------------

elif page == "Assessment":

    st.header("📝 Molecular Chemistry Assessment")

    questions = [
        {
            "question": "What does SMILES represent?",
            "options": [
                "Molecular structure notation",
                "Computer language",
                "Programming software",
                "Chemical element"
            ],
            "answer": "Molecular structure notation"
        },
        {
            "question": "Which software library is used for molecular analysis?",
            "options": ["NumPy", "RDKit", "Matplotlib", "Pandas"],
            "answer": "RDKit"
        },
        {
            "question": "What is a 3D molecular structure?",
            "options": [
                "A flat drawing",
                "A spatial molecular representation",
                "A chemical formula",
                "A table"
            ],
            "answer": "A spatial molecular representation"
        },
        {
            "question": "What does molecular weight measure?",
            "options": [
                "Molecular mass",
                "Temperature",
                "Pressure",
                "Volume"
            ],
            "answer": "Molecular mass"
        },
        {
            "question": "What is used to represent atoms and bonds in a molecule?",
            "options": [
                "Molecular structure",
                "Spreadsheet",
                "Web browser",
                "Keyboard"
            ],
            "answer": "Molecular structure"
        }
    ]

    answers = []

    with st.form("assessment_form"):

        for i, q in enumerate(questions):

            st.write(f"**Q{i+1}. {q['question']}**")

            answer = st.radio(
                "Select answer:",
                q["options"],
                key=f"question_{i}"
            )

            answers.append(answer)

        submitted = st.form_submit_button("Submit Assessment")

    if submitted:

        score = sum(
            answers[i] == questions[i]["answer"]
            for i in range(len(questions))
        )

        st.success(f"Your Score: {score}/5")

        if score == 5:
            st.balloons()
            st.write("Excellent work!")

        elif score >= 3:
            st.write("Good job! Keep learning.")

        else:
            st.write("Practice more and try again.")

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    """
    <center>
    🧪 <b>Mole Vision</b><br>
    Developed by Subiksha Sri<br>
    Chemistry Virtual Lab
    </center>
    """,
    unsafe_allow_html=True
)
