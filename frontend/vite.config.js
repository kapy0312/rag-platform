import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    host: true,   // 接受區網 / Tailscale 的連線，不只本機
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
})