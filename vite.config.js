import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    watch: {
      // Google Drive virtual FS (G:\My Drive) occasionally throws UVException on native fs.watch during sync/sleep
      usePolling: true,
      interval: 1000,
    },
  },
})
