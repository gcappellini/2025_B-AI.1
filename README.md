# Bioheat Equation GNN Example

This project demonstrates a simple supervised regression task on a chain graph using data generated from the MATLAB solution of the Pennes bioheat equation. The workflow is designed for students with first experience in AI and graph neural networks.

## Getting Started

### 1. Download and Install Visual Studio Code
- Go to the official website: https://code.visualstudio.com/
- Download the installer for your operating system (Windows, macOS, or Linux).
- Follow the installation instructions on the website.

### 2. Clone or Download This Repository
- Open a terminal and run:
  ```sh
  git clone https://github.com/gcappellini/2025_B-AI.1.git
  ```
  Or download the ZIP and extract it.

### 3. Install Python (if not already installed)
- Download Python from https://www.python.org/downloads/
- Install Python 3.8 or newer.

### 4. Set Up a Virtual Environment (Recommended)
- In the project folder, run:
  ```sh
  python -m venv venv
  source venv/bin/activate  # On Windows: venv\Scripts\activate
  ```

### 5. Install Dependencies
- With the virtual environment activated, run:
  ```sh
  pip install -r requirements.txt
  ```

### 6. Open the Project in VS Code
- Launch VS Code.
- Open the project folder (`File` > `Open Folder...`).
- Install the Python extension for VS Code if prompted.

### 7. Run the Example
- Open `main.py` in VS Code.
- Run the script (using the built-in terminal or the Run button).

## Notes
- The script expects a file named `matlab_bioheat_data.csv` in the same folder as `main.py`.
- The script will train a simple neural network and plot predictions vs. ground truth.

---

For any issues, please contact the project maintainer.
