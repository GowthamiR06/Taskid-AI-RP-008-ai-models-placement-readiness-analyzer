"""Central configuration: assessment dimensions, weights, labels and company profiles."""

RANDOM_STATE = 42

# Ordinal encodings for categorical skills (order matters: low -> high)
CODING_MAP = {"Beginner": 0.3, "Intermediate": 0.6, "Advanced": 1.0}
SOFT_MAP = {"Low": 0.3, "Medium": 0.6, "High": 1.0}
DOMAIN_MAP = {"Basic": 0.3, "Intermediate": 0.6, "Expert": 1.0}

# Weights of the multi-dimensional readiness score (must sum to 1.0)
WEIGHTS = {
    "cgpa": 0.20,
    "attendance": 0.10,
    "internships": 0.15,
    "projects": 0.10,
    "certifications": 0.05,
    "communication_score": 0.10,
    "aptitude_score": 0.10,
    "coding_skills": 0.10,
    "soft_skills": 0.05,
    "domain_knowledge": 0.05,
}

# Human friendly names
LABELS = {
    "cgpa": "CGPA",
    "attendance": "Attendance",
    "internships": "Internships",
    "projects": "Projects",
    "certifications": "Certifications",
    "communication_score": "Communication",
    "aptitude_score": "Aptitude",
    "coding_skills": "Coding Skills",
    "soft_skills": "Soft Skills",
    "domain_knowledge": "Domain Knowledge",
}

# Dimension groups (Academic, Experience, Technical, Soft skills, Certifications)
GROUPS = {
    "Academic": ["cgpa", "attendance"],
    "Experience": ["internships", "projects"],
    "Technical": ["coding_skills", "domain_knowledge"],
    "Soft Skills": ["communication_score", "aptitude_score", "soft_skills"],
    "Certifications": ["certifications"],
}

# Features given to the ML model
FEATURES = [
    "age", "cgpa", "attendance", "internships", "projects", "certifications",
    "coding_skills", "soft_skills", "communication_score", "aptitude_score",
    "domain_knowledge",
]

CATEGORY_ORDER = ["Low", "Average", "Good", "Excellent"]
CATEGORY_COLORS = {"Low": "#EF4444", "Average": "#F59E0B", "Good": "#10B981", "Excellent": "#3B82F6"}

# Valid ranges used for input validation (min, max)
RANGES = {
    "age": (17, 40),
    "cgpa": (0, 10),
    "attendance": (0, 100),
    "internships": (0, 10),
    "projects": (0, 20),
    "certifications": (0, 20),
    "communication_score": (0, 100),
    "aptitude_score": (0, 100),
}
CHOICES = {
    "coding_skills": list(CODING_MAP),
    "soft_skills": list(SOFT_MAP),
    "domain_knowledge": list(DOMAIN_MAP),
}

# Normalisation caps for count-based dimensions
CAPS = {"internships": 3, "projects": 6, "certifications": 4}

# Company-specific profiles (bonus feature). Weights are re-normalised automatically.
COMPANY_PROFILES = {
    "Service-based (TCS / Infosys / Wipro type)": {
        "weights": {"cgpa": 0.20, "attendance": 0.10, "aptitude_score": 0.25,
                    "communication_score": 0.20, "coding_skills": 0.10,
                    "soft_skills": 0.05, "projects": 0.05, "internships": 0.05},
        "min_cgpa": 6.0, "threshold": 5.5,
    },
    "Product-based (Google / Microsoft / Amazon type)": {
        "weights": {"coding_skills": 0.25, "aptitude_score": 0.15, "projects": 0.15,
                    "internships": 0.15, "cgpa": 0.10, "domain_knowledge": 0.10,
                    "communication_score": 0.05, "certifications": 0.05},
        "min_cgpa": 7.0, "threshold": 7.0,
    },
    "Data & Analytics firms": {
        "weights": {"domain_knowledge": 0.20, "coding_skills": 0.20, "projects": 0.15,
                    "certifications": 0.10, "aptitude_score": 0.15, "cgpa": 0.10,
                    "communication_score": 0.10},
        "min_cgpa": 6.5, "threshold": 6.5,
    },
    "Startups": {
        "weights": {"projects": 0.25, "internships": 0.20, "coding_skills": 0.20,
                    "soft_skills": 0.10, "communication_score": 0.10,
                    "domain_knowledge": 0.10, "cgpa": 0.05},
        "min_cgpa": 0.0, "threshold": 6.0,
    },
}
