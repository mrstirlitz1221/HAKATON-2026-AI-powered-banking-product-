import requests

payload = {
    "applicant_name": "Test client",
    "personal_number": "20501200123456",
    "age": 35,
    "monthly_income": 60000,
    "employment_years": 7,
    "loan_amount": 500000,
    "loan_term_months": 24,
    "interest_rate": 25,
    "past_due_30d": 0,
    "inquiries_6m": 1,
}

response = requests.post("http://127.0.0.1:5000/api/score", json=payload, timeout=10)
print(response.status_code)
print(response.json())
