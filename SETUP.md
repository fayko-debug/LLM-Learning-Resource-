# Set up your computer (Windows)

You only do this once. By the end you can open a lesson and run code in it.

You will install two things:

- **Python**, the language that runs your code.
- **VS Code**, the editor where you read lessons and write code.

## 1. Install Python

Follow these steps even if you already have Python. A second version won't interfere with the one you have.

1. Go to [python.org/downloads](https://www.python.org/downloads/) and install the **Python install manager**. It is also in the [Microsoft Store](https://apps.microsoft.com/detail/9NQ7512CXL7T).
2. Open the Start menu, type `PowerShell` and press Enter. This opens a terminal, a window where you type commands.
3. Type this command and press Enter:

   ```powershell
   pymanager install 3.13
   ```

4. Check that it worked. This should list a 3.13 version:

   ```powershell
   pymanager list
   ```

This guide types `pymanager` where other guides type `py`. On a computer that has had Python before, `py` can belong to an older tool that doesn't understand `install`.

The course uses Python 3.13 because PyTorch, which you need from lesson 19, supports it on Windows. The very newest Python release is sometimes not supported yet.

## 2. Install VS Code

1. Download it from [code.visualstudio.com](https://code.visualstudio.com/) and run the installer.
2. Open VS Code and press `Ctrl+Shift+X` to open Extensions.
3. Search for and install **Python** and **Jupyter**, both published by Microsoft.

## 3. Get the course files

1. On this repository's GitHub page, click the green **Code** button, then **Download ZIP**.
2. Right-click the downloaded file, choose **Extract All**, and pick a folder you will remember, such as Documents.
3. In VS Code, choose **File > Open Folder** and select the extracted folder that contains `README.md`.
4. If VS Code asks whether you trust the authors, choose **Yes**. Notebooks can't run until you do.

## 4. Create the course environment

An environment is a private folder of Python packages for one project. It keeps this course separate from anything else on your computer.

In VS Code, choose **Terminal > New Terminal**, then run these two commands one at a time:

```powershell
pymanager exec -V:3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The second command can take a minute.

## 5. Open lesson 1

1. In the file list on the left, open `lessons`, then `01-setup-and-first-programs`, then `lesson.ipynb`.
2. Click **Select Kernel** at the top right, choose **Python Environments**, then choose the one named `.venv`. If you don't see **Python Environments**, choose **Select Another Kernel** first. The kernel is the running Python that executes your code.
3. Click the first code cell and press `Shift+Enter`.

If a message appears under the cell, you are ready to learn.

## Getting new lessons

New lessons are added over time. To add one without losing your work:

1. Download the ZIP file again and extract it to a **different** folder, such as Downloads.
2. Open its `lessons` folder and copy the new lesson's folder.
3. Paste it into the `lessons` folder of the course you already set up.

Don't copy over lessons you have started, because that replaces your answers.

Some lessons need extra packages, and each one gives the command at the top. From lesson 19 you need PyTorch, which is a download of several GB:

```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

From lesson 29 you also need the libraries for working with published models:

```powershell
.venv\Scripts\python -m pip install transformers accelerate peft datasets bitsandbytes
```

These lessons download models from Hugging Face into a hidden folder named `.cache` in your user folder. Most are a few hundred MB. The 3B model in the last fine-tuning project is about 6 GB.

## If something goes wrong

| What you see | What to try |
| --- | --- |
| `can't open file ... install` | You typed `py install`, and an older Python launcher answered. Use `pymanager install 3.13` instead. |
| `pymanager` is not recognized | Check that you installed the **Python install manager**, not a standalone Python installer. Then close the terminal and open a new one. If it still fails, search Start for "Manage app execution aliases" and turn on the Python entries. |
| `.venv` is not in the kernel list | Press `Ctrl+Shift+P`, run **Developer: Reload Window**, then try again. |
| `requirements.txt` not found | The wrong folder is open. Use **File > Open Folder** and pick the one that contains `README.md`. |
| `CUDA out of memory` | Restart the kernel, close games and other programs that use the graphics card, and lower the batch size. |
| `torch.cuda.is_available()` is `False` | You have the version of PyTorch without card support. Run `.venv\Scripts\python -m pip uninstall torch torchvision`, then the PyTorch command above again. Update your NVIDIA driver if that doesn't help. |
| A warning about unauthenticated requests or symlinks from Hugging Face | You can ignore it. |
| VS Code asks to install `ipykernel` | Run the second command in step 4 again, and check that you selected `.venv`. |
