"""Rule-based recommendation engine (turns weak areas into actionable advice)."""

# (field, test(profile) -> bool, priority, message)
RULES = [
    ("cgpa", lambda p: p["cgpa"] < 7.0, "High",
     "Improve your CGPA by focusing on core subjects and clearing any backlogs."),
    ("attendance", lambda p: p["attendance"] < 75, "Medium",
     "Raise attendance above 75% - many recruiters shortlist on academic standing."),
    ("internships", lambda p: p["internships"] < 1, "High",
     "Gain internship experience (even a short remote one) to boost your profile."),
    ("projects", lambda p: p["projects"] < 2, "High",
     "Build at least 2-3 projects and host them on GitHub to show practical skills."),
    ("certifications", lambda p: p["certifications"] < 1, "Low",
     "Earn a relevant certification (cloud, data, programming) to validate your skills."),
    ("communication_score", lambda p: p["communication_score"] < 70, "High",
     "Practise communication: mock interviews, group discussions and presentations."),
    ("aptitude_score", lambda p: p["aptitude_score"] < 70, "High",
     "Practise aptitude (quant, logical, verbal) for 30-45 minutes every day."),
    ("coding_skills", lambda p: p["coding_skills"] == "Beginner", "High",
     "Strengthen coding: solve DSA problems daily on LeetCode / HackerRank."),
    ("coding_skills", lambda p: p["coding_skills"] == "Intermediate", "Medium",
     "Move from Intermediate to Advanced coding with timed contests and system-design basics."),
    ("soft_skills", lambda p: p["soft_skills"] == "Low", "Medium",
     "Work on teamwork, time management and professional etiquette."),
    ("domain_knowledge", lambda p: p["domain_knowledge"] == "Basic", "Medium",
     "Deepen domain knowledge with a structured course and a domain-specific project."),
]
PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def generate_recommendations(profile: dict, skill_gaps: list) -> list:
    """Return a priority-sorted list of {area, priority, message}."""
    recs = []
    for field, test, priority, message in RULES:
        if test(profile):
            recs.append({"area": field, "priority": priority, "message": message})
    # Add a data-driven hint for the biggest gap vs. successful (placed) students
    if skill_gaps:
        g = skill_gaps[0]
        recs.append({"area": g["dimension"], "priority": "Medium",
                     "message": f"Biggest gap vs. placed students: {g['label']} "
                                f"({g['student']:.0f}% vs benchmark {g['benchmark']:.0f}%). Make it your first focus."})
    if not recs:
        recs.append({"area": "overall", "priority": "Low",
                     "message": "You are on the right track! Keep maintaining your performance "
                                "and start applying to target companies."})
    return sorted(recs, key=lambda r: PRIORITY_ORDER[r["priority"]])
