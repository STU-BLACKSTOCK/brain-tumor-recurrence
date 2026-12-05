# Frontend (React + Vite + TypeScript + Tailwind)

    npm install
    npm run dev          # http://localhost:5173  (proxies /api to http://127.0.0.1:8000)
    npm run build        # type-check + production build

Start the backend first (see ../backend/README.md). To point at another API host set
`VITE_API_URL` (see `.env.example`) or `VITE_PROXY_TARGET` for the dev proxy.

## Status (Phase 3)
Implemented: layout, Overview, New Prediction, backend-driven Processing, Results, Patient Records (+ detail),
Prediction History, MRI Viewer (Niivue: layouts, zoom/pan, slice sliders, side-by-side comparison),
Model Insights (empty states; renders `metrics.json` when training produces it), Documentation, Settings.

Not yet: segmentation overlay data source (the viewer component already accepts `overlayUrl`), DICOM viewing,
Grad-CAM gallery. Niivue and Recharts are lazy-loaded, so the main bundle stays small.

## Try the viewer without patient data
    python ../backend/scripts/make_phantom_nifti.py phantom0.nii.gz
    python ../backend/scripts/make_phantom_nifti.py phantom1.nii.gz --shift 1.0
Upload both for one patient (different timepoints) via New Prediction, then open MRI Viewer and use
"Compare". These phantoms are synthetic blobs, not MRI.
