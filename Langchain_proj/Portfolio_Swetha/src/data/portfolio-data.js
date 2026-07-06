const portfolioData = {
  profile: {
    name: "Swetha P",
    role: "B.E CSE (AI/ML) Student",
    headline: "AI/ML learner building practical, people-friendly software.",
    summary:
      "I am a Computer Science and Engineering student specializing in Artificial Intelligence and Machine Learning at Sri Eshwar College of Engineering. I enjoy turning programming fundamentals into useful tools, from prescription safety checks to productivity apps and attendance systems.",
    location: "Tamil Nadu, India",
    phone: "+91 99940 83741",
    email: "swetha.p2024aiml@sece.ac.in",
    avatar: "/assets/swetha-portfolio-visual.png",
    resume: "/assets/Swetha_P_Resume.pdf",
    linkedin: "https://www.linkedin.com/in/swetha-p-57160a328/",
    github: "https://github.com/SWETHA0306-spec",
  },

  focusAreas: ["AI/ML", "Python", "C and C++", "Data Structures", "Frontend Basics"],

  metrics: [
    { value: "8.46", label: "CGPA up to 2nd semester" },
    { value: "1000+", label: "SkillRack problems solved" },
    { value: "70+", label: "LeetCode problems solved" },
  ],

  highlights: [
    {
      title: "AI-first problem solving",
      text: "Explores OCR, authenticity checks, and safety workflows through the Medical Prescription Verifier project.",
    },
    {
      title: "Strong coding discipline",
      text: "Practices across LeetCode, HackerRank, CodeChef, and SkillRack while building C, C++, Python, and Java fundamentals.",
    },
    {
      title: "Project-minded learning",
      text: "Builds tools with clear users in mind, including attendance tracking, Pomodoro productivity, and project health reporting.",
    },
  ],

  projects: [
    {
      title: "Medical Prescription Verifier",
      date: "Aug 2025",
      category: "AI and safety",
      description:
        "Validates medical prescriptions using OCR, medicine authenticity checks, dosage validation, and drug interaction alerts to reduce prescription errors and misuse.",
      tech: ["OCR", "AI", "Healthcare", "Python"],
      repo: "https://github.com/SWETHA0306-spec/ai_medical_verifier",
      featured: true,
    },
    {
      title: "Cheat Death",
      date: "Jun 2025",
      category: "Python analytics",
      description:
        "Python tool for analyzing project metrics such as bugs per KLOC, efficiency, and quality score, then generating CSV/PDF reports with visual charts.",
      tech: ["Python", "Reports", "Charts", "CSV"],
      repo: "https://github.com/SWETHA0306-spec/cheatdeath",
      featured: true,
    },
    {
      title: "Pomodoro Timer App",
      date: "Feb 2025",
      category: "C++ productivity",
      description:
        "Productivity app with secure login, session timers, streak tracking, and a plant growth motivation system tied to completed focus sessions.",
      tech: ["C++", "Timers", "Authentication", "CLI"],
      repo: "https://github.com/SWETHA0306-spec/pomodoro_app",
    },
    {
      title: "Attendance Tracker",
      date: "Dec 2024",
      category: "C system",
      description:
        "Interactive attendance management system that records students, defaults new students to Absent, and updates attendance through simple input.",
      tech: ["C", "Records", "Student Tools"],
      repo: "https://github.com/SWETHA0306-spec/Attendance-tracker",
    },
    {
      title: "Portfolio Website",
      date: "Sep 2024",
      category: "Frontend",
      description:
        "Responsive portfolio website using HTML, CSS, and JavaScript to present personal details, projects, and interactive UI.",
      tech: ["HTML", "CSS", "JavaScript", "GitHub"],
      repo: "https://github.com/SWETHA0306-spec",
    },
  ],

  skills: [
    {
      group: "Programming",
      items: ["C", "Python", "C++", "Java", "Data Structures"],
    },
    {
      group: "Web Technologies",
      items: ["HTML", "CSS", "JavaScript basics"],
    },
    {
      group: "Tools",
      items: ["VS Code", "Git", "GitHub", "Excel", "PowerPoint", "Canva", "Eclipse IDE"],
    },
    {
      group: "Core Concepts",
      items: ["OOP concepts", "DBMS", "Data Structures"],
    },
  ],

  education: [
    {
      name: "Sri Eshwar College of Engineering",
      detail: "B.E Computer Science and Engineering (AI/ML)",
      score: "CGPA 8.46 up to 2nd semester",
      period: "2024 - 2028",
    },
    {
      name: "Vighneswar Vidhya Mandhir MHSS",
      detail: "Higher Secondary Certificate",
      score: "93.1%",
      period: "2022 - 2024",
    },
    {
      name: "Venkitraj Matriculation School",
      detail: "Secondary School Leaving Certificate",
      score: "96.2%",
      period: "2021 - 2022",
    },
  ],

  codingProfiles: [
    {
      name: "LeetCode",
      stat: "70+ problems solved",
      detail: "Global rank 19,95,020",
    },
    {
      name: "HackerRank",
      stat: "3 Star C, 2 Star Python, 1 Star C++",
      detail: "Multi-language practice",
    },
    {
      name: "CodeChef",
      stat: "Problem Solver Gold Badge",
      detail: "Daily Streak Silver Badge",
    },
    {
      name: "SkillRack",
      stat: "1000+ problems solved",
      detail: "10 certificates, 290+ bronzes, rank 15228",
    },
  ],

  certifications: [
    {
      name: "Python Essentials 1",
      issuer: "Cisco Academy",
      date: "Dec 2025",
    },
    {
      name: "Introduction to Generative AI",
      issuer: "IBM SkillsBuild",
      date: "Jul 2025",
    },
    {
      name: "Introduction to Python",
      issuer: "Sololearn",
      date: "May 2025",
    },
    {
      name: "Mastering Data Structure Using C and C++",
      issuer: "Udemy",
      date: "May 2025",
    },
    {
      name: "C Training and CPP Training",
      issuer: "Spoken Tutorial Project, IIT Bombay",
      date: "Dec 2024",
    },
  ],
};

export default portfolioData;
