## Chronic Kidney Disease (CKD) Dataset Description

This project uses a Chronic Kidney Disease (CKD) dataset to train and evaluate the hardware-aware neural architecture search model.

### Dataset Overview
The CKD dataset contains clinical and laboratory data for patients, with the goal of predicting the presence of chronic kidney disease. Each row represents a patient, and each column is a clinical feature or test result.

### Features Used in the Model
The following features are included in the dataset and used for model training:

- Age: Age of the patient (years)
- Blood Pressure (bp): Blood pressure (mm/Hg)
- Specific Gravity (sg): Urine specific gravity
- Albumin (al): Albumin levels in urine
- Sugar (su): Sugar levels in urine
- Red Blood Cells (rbc): Red blood cell count (normal/abnormal)
- Pus Cell (pc): Pus cell count (normal/abnormal)
- Pus Cell Clumps (pcc): Presence of pus cell clumps (present/not present)
- Bacteria (ba): Presence of bacteria (present/not present)
- Blood Glucose Random (bgr): Random blood glucose (mg/dl)
- Blood Urea (bu): Blood urea (mg/dl)
- Serum Creatinine (sc): Serum creatinine (mg/dl)
- Sodium (sod): Sodium (mEq/L)
- Potassium (pot): Potassium (mEq/L)
- Hemoglobin (hemo): Hemoglobin (gms)
- Packed Cell Volume (pcv): Packed cell volume
- White Blood Cell Count (wc): White blood cell count (cells/cumm)
- Red Blood Cell Count (rc): Red blood cell count (millions/cmm)
- Hypertension (htn): Hypertension (yes/no)
- Diabetes Mellitus (dm): Diabetes mellitus (yes/no)
- Coronary Artery Disease (cad): Coronary artery disease (yes/no)
- Appetite (appet): Appetite (good/poor)
- Pedal Edema (pe): Pedal edema (yes/no)
- Anemia (ane): Anemia (yes/no)
- Class: Target variable (ckd/notckd)

> Note: Some features may be encoded or renamed in the code for processing.

### Target Variable
- **class**: Indicates whether the patient has chronic kidney disease (1) or not (0).

---
This dataset enables the model to learn patterns associated with CKD, supporting early detection and intervention.