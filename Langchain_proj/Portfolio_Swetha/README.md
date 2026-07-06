# Swetha P Portfolio

A Vite portfolio website built with HTML, CSS, and JavaScript. It is ready for Vercel deployment.

## Update Content

Most portfolio content lives in:

```text
src/data/portfolio-data.js
```

Edit that file to update profile links, project descriptions, skills, education, coding profiles, and certifications. The page will render those changes automatically.

## Update Resume

Replace this file when a new resume is ready:

```text
public/assets/Swetha_P_Resume.pdf
```

## Run Locally

```bash
npm install
npm run dev
```

Then open the local Vite URL shown in the terminal.

## Build

```bash
npm run build
```

The production files will be created in `dist/`.

## Deploy To Vercel

Push this folder to GitHub, import the repository in Vercel, and keep the default Vite settings:

- Build command: `npm run build`
- Output directory: `dist`
