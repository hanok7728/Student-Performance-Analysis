from flask import Flask, request, render_template_string
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# ------------------ SAMPLE DATASET ------------------
data = pd.DataFrame({
    'Attendance': [85, 60, 40, 90, 50, 75, 30, 95],
    'Internal_Marks': [78, 55, 30, 88, 45, 70, 25, 92],
    'Assignments': [80, 50, 35, 85, 40, 72, 20, 90],
    'GPA': [7.5, 6.0, 4.5, 8.2, 5.2, 7.0, 4.0, 9.0],
    'Result': [1, 1, 0, 1, 0, 1, 0, 1]
})

X = data[['Attendance', 'Internal_Marks', 'Assignments', 'GPA']]
y = data['Result']

model = LogisticRegression()
model.fit(X, y)

# ------------------ STORE STUDENTS ------------------
students = []

# ------------------ HTML DASHBOARD ------------------
html_page = """
<!DOCTYPE html>
<html>
<head>
    <title>Student Dashboard</title>
    <style>
        body {
            font-family: Arial;
            background: #f4f6f8;
            margin: 0;
        }
        .header {
            background: #4f46e5;
            color: white;
            padding: 20px;
            text-align: center;
            font-size: 28px;
        }
        .container {
            display: flex;
            padding: 30px;
            gap: 30px;
        }
        .card {
            background: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        }
        .form-card {
            width: 35%;
        }
        .table-card {
            width: 65%;
        }
        input, button {
            width: 100%;
            padding: 12px;
            margin-top: 12px;
            font-size: 16px;
        }
        button {
            background: #4f46e5;
            color: white;
            border: none;
            cursor: pointer;
        }
        button:hover {
            background: #4338ca;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }
        th, td {
            border: 1px solid #ddd;
            padding: 10px;
            text-align: center;
        }
        th {
            background: #e5e7eb;
        }
        .pass {
            color: green;
            font-weight: bold;
        }
        .fail {
            color: red;
            font-weight: bold;
        }
    </style>
</head>
<body>

<div class="header">
    Student Performance Prediction Dashboard
</div>

<div class="container">

    <div class="card form-card">
        <h2>Add Student</h2>
        <form method="POST">
            <input type="text" name="name" placeholder="Student Name" required>
            <input type="number" name="attendance" placeholder="Attendance %" required>
            <input type="number" name="internal" placeholder="Internal Marks" required>
            <input type="number" name="assignments" placeholder="Assignments Marks" required>
            <input type="number" step="0.1" name="gpa" placeholder="GPA" required>
            <button type="submit">Add Student</button>
        </form>
    </div>

    <div class="card table-card">
        <h2>Student List</h2>
        <table>
            <tr>
                <th>Name</th>
                <th>Attendance</th>
                <th>Internal</th>
                <th>Assignments</th>
                <th>GPA</th>
                <th>Result</th>
            </tr>
            {% for s in students %}
            <tr>
                <td>{{ s.name }}</td>
                <td>{{ s.attendance }}</td>
                <td>{{ s.internal }}</td>
                <td>{{ s.assignments }}</td>
                <td>{{ s.gpa }}</td>
                <td class="{{ 'pass' if s.result == 'PASS' else 'fail' }}">
                    {{ s.result }}
                </td>
            </tr>
            {% endfor %}
        </table>
    </div>

</div>

</body>
</html>
"""

# ------------------ ROUTE ------------------
@app.route("/", methods=["GET", "POST"])
def dashboard():
    if request.method == "POST":
        name = request.form['name']
        attendance = float(request.form['attendance'])
        internal = float(request.form['internal'])
        assignments = float(request.form['assignments'])
        gpa = float(request.form['gpa'])

        pred = model.predict([[attendance, internal, assignments, gpa]])
        result = "PASS" if pred[0] == 1 else "FAIL"

        students.append({
            "name": name,
            "attendance": attendance,
            "internal": internal,
            "assignments": assignments,
            "gpa": gpa,
            "result": result
        })

    return render_template_string(html_page, students=students)

# ------------------ RUN ------------------
if __name__ == "__main__":
    app.run(debug=True)