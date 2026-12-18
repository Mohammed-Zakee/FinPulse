import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// BASE lets the same build work on Vercel ("/") and GitHub Pages ("/FinPulse/").
export default defineConfig({ plugins: [react()], base: process.env.BASE ?? '/' });
