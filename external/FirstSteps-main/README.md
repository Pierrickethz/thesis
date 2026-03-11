# FirstSteps  with your local development environment
Simple exercises to learn Git, Python, ruff, mypy, pre-commit. The goal is to get you started with most of the development tools we use in the IDEAL Lab and understand why we use them.

😱 Someone left the code buggy and messy. Your task is to fix it.

## The Steps

### 0. Setup
1. [VSCode Setup](https://github.com/IDEALLab/lab-handbook/blob/feature_onboarding_IT/onboarding_IT_guides/vscode.md). We will use Ruff, pre-commit, and Mypy to check the code. See [here](https://github.com/IDEALLab/lab-handbook/blob/feature_onboarding_IT/onboarding_IT_guides/vscode.md#linting--formatting-with-ruff-) for more details.
2. [Git workflow](https://github.com/IDEALLab/lab-handbook/blob/feature_onboarding_IT/onboarding_IT_guides/git_workflow.md)
3. [Python Setup](https://github.com/IDEALLab/lab-handbook/blob/feature_onboarding_IT/onboarding_IT_guides/python_setup.md)

### 1. Git setup
Open your terminal and clone the repository.
```bash
git clone git@github.com:IDEALLab/FirstSteps.git
```

Open the repository in VSCode.

Create a new branch `fix-code-<your-name>` for your changes. Replace `<your-name>` with your name.
<details>
<summary>Manual execution</summary>

```bash
git checkout -b fix-code-<your-name>
```
</details>

### 2. Make a virtual environment
See miniconda setup in [Python Setup](https://github.com/IDEALLab/lab-handbook/blob/feature_onboarding_IT/onboarding_IT_guides/python_setup.md).


### 3. Install the project and its dependencies
You can have a look at the [pyproject.toml](pyproject.toml) file to see the dependencies and how to declare a python project, e.g.:
```toml
[project]
name = "first_steps"
dependencies = [
    "numpy >= 2.0.0",
]
```
This is especially useful if you want to install the project and its dependencies in a virtual environment with a single command (and reproduce the experiments as you can keep track of the exact version of the dependencies).

Install the project and its dependencies with:
```bash
pip install -e .
```

### 4. Run the code
```bash
python first_steps/execute_me.py
```
if you get an error, it is normal 🤝. We will fix it in the next step.

### 5. Formatting and checking the code with Ruff

Either you installed it in your VSCode and it should trigger on save and suggest fixes (recommended), or
<details>
<summary>Manual execution</summary>
or you can execute ruff manually by running the following commands in the terminal:

```bash
ruff format . # this will format the code
ruff check . # this will check the code and give you a list of errors and warnings
```
the first command will format the code according to the [Ruff](https://github.com/astral-sh/ruff) style guide. The second command will check the code for errors and warnings.

</details>

Take the time to fix the errors and appreciate the benefits of having a linter and formatter 😎.

> [!NOTE]
> You can adjust the Ruff configuration in the [pyproject.toml](pyproject.toml) file.

### 6. Check the code with Mypy and fix the errors
Now that the code is formatted and more readable, it is easier to debug. We'll use Mypy to check the code for type errors. Again, either you installed it in your VSCode and it should trigger on save and suggest fixes (recommended), or
<details>
<summary>Manual execution</summary>
 you can execute mypy manually by running the following command in the terminal:

```bash
mypy .
```
</details>
Fix the errors mypy finds. Mypy and Ruff combined will save you a lot of time in the long run and are easy to setup. We encourage you to use them in your projects.

> [!TIP]
> There are 2 errors.

### 7. Run the code again

```bash
python first_steps/execute_me.py
```

Now the code should run without error.

### 8. Commit your changes
Either via VSCode or via the terminal.
<details>
<summary>Manual execution</summary>

```bash
git add first_steps/execute_me.py
git commit -m "Fix code"
git push --set-upstream origin fix-code-<your-name> # replace <your-name> with your name
```
</details>

### 9. Create a pull request
Go to https://github.com/IDEALLab/FirstSteps and click on the "Pull requests" tab. Click on "New pull request". Select main as the base branch and your branch as the compare branch. Review your changes in Github.

Add a description of your changes and click on "Create pull request". See if the continuous integration (CI) checks pass.

> [!NOTE]
> Our CI checks are defined in the [.github/workflows](.github/workflows) folder. They basically run ruff, mypy, and pre-commit hooks.

### 10. The CI failed 🥲
It seems we forgot to launch the pre-commit hooks. Let's fix it.

```bash
pre-commit install # This will trigger the pre-commit hooks on every commit (see .pre-commit-config.yaml)
```

Now, since we already committed the changes, we need to launch the pre-commit hooks again.

```bash
pre-commit run --all-files
```
Let's fix the issues and commit again. 
> [!HINT]
> It is a typo.

```bash
git add first_steps/execute_me.py
git commit -m "Fix pre-commit errors"
git push
```

### 11. Second look at the Pull Request 🧐

Go back to the Pull Request and see if the CI checks pass. If they do, you can add @SoheylM as reviewer.

> [!WARNING]
> DO NOT MERGE YOUR PR. This repository is used for training purposes.


## Acknowledgments

This repository is inspired by the [exercises](https://gitlab.ethz.ch/sis/courses/python/vscode/exercise) from the Python course at ETH Zurich from Gerhard Bräunlich.
