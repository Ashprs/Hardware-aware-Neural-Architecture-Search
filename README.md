# Hardware-Aware Neural Architecture Search (NAS) Model (Using Cuckoo Search Algorithm)

## Model Description
This project implements a **hardware-aware neural architecture search (NAS)** framework that combines an Artificial Neural Network (ANN) with a metaheuristic optimization technique, the **Cuckoo Search Algorithm**. The model is designed to automatically discover optimal neural network architectures and hyperparameters while being aware of hardware constraints such as latency, memory usage, and energy consumption while maintaining a minimum model accuracy of 80%.

### Hybrid ANN + Cuckoo Search
- **Artificial Neural Network (ANN):** The core predictive model, whose architecture (number of layers, neurons, activation functions, etc.) is dynamically determined.
- **Cuckoo Search Algorithm:** A bio-inspired optimization algorithm that explores the space of possible ANN architectures and hyperparameters, using mechanisms like random initialization, fitness evaluation, and Levy flights for exploration.
- **Self-Awareness:** The model evaluates not only prediction accuracy but also hardware metrics (latency, memory, energy) during training. These metrics are incorporated into the fitness function, making the search process hardware-aware and adaptive.

## Model Architecture (Step-by-Step)
1. **Data Preprocessing:**
	- Loads and cleans the dataset, encodes categorical variables, and separates features and target.
2. **Initialization:**
	- Randomly generates a population of candidate neural network configurations (nests), each with different hyperparameters and feature selections.
3. **Optimization Loop:**
	- For a set number of iterations, each candidate model is built, trained, and evaluated for both accuracy and hardware metrics.
	- A fitness function combines accuracy and hardware costs to guide the search.
	- The best solutions are perturbed using Levy flights to explore new configurations.
4. **Hardware Metrics:**
	- During evaluation, the model measures inference latency, memory usage, and energy consumption, making the search process self-aware and hardware-adaptive.
5. **Output:**
	- The best-performing model configuration and its selected features are reported.

## Business Benefits
- **Optimized Performance:** Automatically finds neural network architectures that balance accuracy and hardware efficiency, reducing operational costs.
- **Resource Efficiency:** Ensures models are deployable on resource-constrained devices (edge, IoT, mobile) by considering hardware metrics.
- **Reduced Time-to-Market:** Automates the model design process, reducing the need for manual tuning and accelerating deployment.
- **Scalability:** Adaptable to different datasets and hardware platforms, making it suitable for a wide range of business applications.

## Future Enhancements
- **Multi-Objective Optimization:** Extend the fitness function to support more business-driven objectives (e.g., cost, carbon footprint).
- **Support for More Hardware Types:** Integrate direct GPU/TPU profiling and support for heterogeneous hardware environments.
- **Automated Feature Engineering:** Incorporate feature construction and selection as part of the search process for a variety of models.
- **Explainability:** Add modules for model interpretability and explainability to support regulatory and business transparency.
- **Integration with MLOps Pipelines:** Automate deployment, monitoring, and retraining for continuous business value.

---
This model demonstrates a cutting-edge approach to neural architecture search, making it highly relevant for businesses seeking efficient, scalable, and hardware-conscious AI solutions.

--------------------------------------------------------------------------


## Chronic Kidney Disease (CKD) Dataset

This project uses a clinical dataset for chronic kidney disease (CKD) prediction. The dataset contains patient records with features such as age, blood pressure, blood and urine test results, and comorbidities (e.g., hypertension, diabetes, anemia). The target variable indicates the presence or absence of CKD.

**Key Features:**
- Age, blood pressure, specific gravity, albumin, sugar, red blood cells, pus cells, pus cell clumps, bacteria, blood glucose, blood urea, serum creatinine, sodium, potassium, hemoglobin, packed cell volume, white blood cell count, red blood cell count, hypertension, diabetes mellitus, coronary artery disease, appetite, pedal edema, anemia, and class (target).

For a detailed description of each feature, see [CKD_DATASET_DESCRIPTION.md](CKD_DATASET_DESCRIPTION.md).

--------------------------------------------------------------------------
RESULTS:
Positive for CKD testcase: ![positive test case](image-1.png) ![optimized model metrics](image.png)


Negative for CKD testcase: ![negative test case](image-2.png) ![optimized model metrics](image-3.png)

--------------------------------------------------------------------------

Steps to run the model:

Run the following commands in your terminal
1. python -m venv venv
2. venv/Scripts/activate
3. pip install -r requirements.txt
4. streamlit run frontend/app.py


--------------------------------------------------------------------------
INSTRUCTIONS TO USE THE MODEL:
- For every user session on a device, the model currently retrains itself to find the most optimal hyperparameters while considering minimal usage of the hardware resources available and ensuring highest accuracy attainable. Thus the model might take a while to load.
- For sample data to test the model, refer the dataset provided (ckd_dataset.py). The model temporarily refers to the certain attribute values in the following manner:
1. pc (normal - 1 / abnormal - 0)
2. htn, dm, cad, pe, ane (yes - 1 / no - 0)

--------------------------------------------------------------------------

DISCLAIMER:
- The current computation of total hardware cost is an approximation and may not be fully precise. It is subject to further refinement and enhancement; however, it adequately demonstrates the concept of training a model that is aligned with hardware availability and constraints.
