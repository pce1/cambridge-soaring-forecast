import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'
import SoaringViewer from './SoaringViewer.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <SoaringViewer />
  </StrictMode>,
)
