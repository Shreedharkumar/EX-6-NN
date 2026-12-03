<H3>ENTER YOUR NAME:Shreedhar Kumar K J</H3>
<H3>ENTER YOUR REGISTER NO.212224230265</H3>
<H3>EX. NO.6</H3>
<H3>DATE:03-12-2026</H3>
<H1 ALIGN =CENTER>LIVER DISEASE prediction using MLP</H1>
<H3>Aim:</H3>  To construct a  Multi-Layer Perceptron to predict heart attack using Python
<H3>Algorithm:</H3>
Step 1:Import the required libraries: numpy, pandas, MLPClassifier, train_test_split, StandardScaler, accuracy_score, and matplotlib.pyplot.<BR>
Step 2:Load the heart disease dataset from a file using pd.read_csv().<BR>
Step 3:Separate the features and labels from the dataset using data.iloc values for features (X) and data.iloc[:, -1].values for labels (y).<BR>
Step 4:Split the dataset into training and testing sets using train_test_split().<BR>
Step 5:Normalize the feature data using StandardScaler() to scale the features to have zero mean and unit variance.<BR>
Step 6:Create an MLPClassifier model with desired architecture and hyperparameters, such as hidden_layer_sizes, max_iter, and random_state.<BR>
Step 7:Train the MLP model on the training data using mlp.fit(X_train, y_train). The model adjusts its weights and biases iteratively to minimize the training loss.<BR>
Step 8:Make predictions on the testing set using mlp.predict(X_test).<BR>
Step 9:Evaluate the model's accuracy by comparing the predicted labels (y_pred) with the actual labels (y_test) using accuracy_score().<BR>
Step 10:Print the accuracy of the model.<BR>
Step 11:Plot the error convergence during training using plt.plot() and plt.show().<BR>
<H3>Program: </H3>
Insert your code here


~~~

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load dataset
data = pd.read_csv(
    'Indian Liver Patient Dataset (ILPD).csv',
    header=None
)

# Assign column names
data.columns = [
    'Age', 'Gender', 'TB', 'DB',
    'Alkphos', 'Sgpt', 'Sgot',
    'TP', 'ALB', 'AG_Ratio', 'Selector'
]

# Handle missing values
data['AG_Ratio'] = pd.to_numeric(
    data['AG_Ratio'], errors='coerce'
)

data.dropna(inplace=True)

# Encode gender
data['Gender'] = data['Gender'].map({
    'Male': 1,
    'Female': 0
})

# Separate features and target
X = data.drop('Selector', axis=1).values
y = data['Selector'].values

# Convert target labels:
# 1 = Liver disease
# 2 = No liver disease
y = np.where(y == 1, 1, 0)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Normalize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create MLP model
mlp = MLPClassifier(
    hidden_layer_sizes=(100, 100),
    max_iter=1000,
    random_state=42,
    early_stopping=True
)

# Train model
mlp.fit(X_train, y_train)

training_loss = mlp.loss_curve_

# Make predictions
y_pred = mlp.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("LIVER DISEASE PREDICTION USING MLP")
print("-----------------------------------")
print("Accuracy:", accuracy)

# Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(conf_matrix)

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=[
        'No Liver Disease',
        'Liver Disease'
    ],
    zero_division=0
))

# Plot training loss convergence
plt.figure(figsize=(8, 5))
plt.plot(training_loss, color='blue')

plt.title("MLP Training Loss Convergence")
plt.xlabel("Iterations")
plt.ylabel("Training Loss")
plt.grid(True)
plt.show()

# Plot confusion matrix
plt.figure(figsize=(6, 5))
plt.imshow(conf_matrix, cmap='Blues')
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], [
    'No Disease', 'Liver Disease'
])
plt.yticks([0, 1], [
    'No Disease', 'Liver Disease'
])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, conf_matrix[i, j],
            ha='center', va='center'
        )

plt.tight_layout()
plt.show()

~~~

<H3>Output:</H3>
<img width="997" height="387" alt="image" src="https://github.com/user-attachments/assets/c4d2e392-daf3-47d8-bd16-c77a8e1721d1" />

<img width="942" height="597" alt="image" src="https://github.com/user-attachments/assets/70fc6504-bb09-4598-8755-d2d03085e640" />

<img width="843" height="585" alt="image" src="https://github.com/user-attachments/assets/0141d486-ff6e-424d-bcec-5675d169feec" />







<H3>Results:</H3>
Thus, an ANN with MLP is constructed and trained to predict the heart attack using python.
