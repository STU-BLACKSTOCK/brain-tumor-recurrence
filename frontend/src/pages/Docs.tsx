import type { ReactNode } from 'react'
import Badge, { type Tone } from '../components/ui/Badge'
import { Card } from '../components/ui/Card'
import { PageHeader, Spinner } from '../components/ui/misc'
import { useAsync } from '../hooks/useAsync'
import { api } from '../services/api'

type Status = 'Implemented' | 'Demo only' | 'Planned' | 'Future research'
const TONE: Record<Status, Tone> = { Implemented: 'teal', 'Demo only': 'amber', Planned: 'navy', 'Future research': 'neutral' }
const St = ({ s }: { s: Status }) => <Badge tone={TONE[s]}>{s}</Badge>

const SECTIONS = [
  ['objective', 'Project objective'], ['datasets', 'Dataset information'], ['modalities', 'MRI modalities'],
  ['pipeline', 'Processing pipeline'], ['models', 'Model architecture'], ['metrics', 'Evaluation metrics'],
  ['limitations', 'Known limitations'], ['status', 'Implementation status'],
] as const

function Section({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section id={id} className="scroll-mt-6">
      <h2 className="mb-3 text-base font-semibold">{title}</h2>
      <Card className="space-y-3 px-6 py-5 text-sm leading-relaxed text-ink-soft">{children}</Card>
    </section>
  )
}

const PIPELINE_STATUS: Record<string, Status> = {
  input_validation: 'Implemented',
  mri_preprocessing: 'Implemented',
  tumor_segmentation: 'Implemented',
  feature_extraction: 'Implemented',
  multimodal_fusion: 'Implemented',
  recurrence_prediction: 'Implemented',
  explainability: 'Implemented',
  result_generation: 'Implemented',
}

export default function Docs() {
  const stages = useAsync(api.pipelineStages)
  return (
    <>
      <PageHeader title="Documentation" description="What this research prototype is, what is implemented today, and what is still to be built." />
      <div className="grid gap-8 lg:grid-cols-[200px_1fr]">
        <nav className="hidden lg:block" aria-label="Sections">
          <ul className="sticky top-4 space-y-1 text-sm">
            {SECTIONS.map(([id, t]) => <li key={id}><a href={`#${id}`} className="block rounded px-2 py-1 text-ink-soft hover:bg-black/5 hover:text-ink">{t}</a></li>)}
          </ul>
        </nav>
        <div className="min-w-0 space-y-8">
          <Section id="objective" title="Project objective">
            <p>The system is designed to estimate the likelihood of brain tumor recurrence or progression after treatment by combining longitudinal MRI,
              tumor segmentation, radiomics and deep features, and clinical/treatment information. The initial target is recurrence/progression within
              <b> six months</b> of a defined prediction timepoint.</p>
            <p>This is a <b>research prototype</b>. It is not a clinically validated diagnostic system and its outputs must not inform clinical decisions.
              Model 1 (clinical-only baseline) is trained and integrated for end-to-end verification; imaging and multimodal models (Models 2–5) are next.</p>
          </Section>

          <Section id="datasets" title="Dataset information">
            <p>Candidate public datasets under evaluation (all hosted on The Cancer Imaging Archive, TCIA): <b>MU-Glioma-Post</b>, <b>RHUH-GBM</b>, <b>UCSD-PTGBM</b>, and <b>CFB-GBM</b>.</p>
            <p><b>Curated primary cohort:</b> <b>MU-Glioma-Post</b> (203 screened; <code>107</code> eligible progression-free at <code>T0 = Timepoint_1</code> with 6-month follow-up: <code>62</code> positive / <code>45</code> negative; split 80 dev / 27 frozen test). Treatment flags enforce <code>start_date &le; T0</code> to prevent leakage. Full NIfTI MRI volumes + 4-label tumor masks (<code>106/107</code> at <code>Timepoint_1</code>; <code>56</code> longitudinal <code>Timepoint_1 &rarr; Timepoint_2</code> pairs) are processed in RAS <code>1 mm</code> space.</p>
            <p><b>Curated radiomics cohort (Model 2 PyRadiomics):</b> <b>CFB-GBM</b> (<code>10.7937/v9pn-2f200</code>, <code>264</code> screened &rarr; <code>181</code> usable at baseline <code>t0</code> with clean 6-month PFS labels: <code>110</code> positive / <code>71</code> negative; split 135 dev / 46 frozen test; pre-extracted official <code>PyRadiomics v3.1.0</code> <code>T1ce</code> + <code>FLAIR</code> GTV features, ~7 MB metadata; caveat: deceased-only retrospective cohort).</p>
            <p><b>External baseline check:</b> <b>RHUH-GBM</b> clinical metadata (<code>n = 40</code>, <code>T0 = early post-op &le; 72 h</code>, 18 positive / 22 negative).</p>
            <p><b>Label caution.</b> Tumor already visible on the MRI at the prediction timepoint (residual or early recurrent disease) is not the same as
              <i> future</i> recurrence. Labels must use only information available at the prediction timepoint, with outcomes taken from later follow-up.</p>
          </Section>

          <Section id="modalities" title="MRI modalities">
            <ul className="list-disc space-y-1 pl-5">
              <li><b>T1</b> — anatomical structure.</li>
              <li><b>T1ce</b> (post-contrast T1) — highlights enhancing tumor where the blood–brain barrier is disrupted.</li>
              <li><b>T2</b> and <b>FLAIR</b> — fluid-sensitive; show edema and non-enhancing abnormality.</li>
              <li><b>ADC</b> (diffusion) and <b>perfusion</b> — optional, where available; provide cellularity and vascularity information.</li>
            </ul>
            <p>Uploads accepted: NIfTI (<code>.nii</code>, <code>.nii.gz</code>) and DICOM series as a <code>.zip</code>. Each volume is tagged with a modality and a timepoint.
              The viewer currently displays NIfTI only.</p>
          </Section>

          <Section id="pipeline" title="Processing pipeline">
            <p>Each prediction passes through the stages below. Stage definitions are served live by the backend.</p>
            {stages.loading ? <Spinner /> : (
              <ol className="divide-y divide-line rounded-md border border-line">
                {(stages.data ?? []).map((s, i) => (
                  <li key={s.key} className="flex items-start justify-between gap-4 px-4 py-3">
                    <div><p className="font-medium text-ink">{i + 1}. {s.title}</p><p className="text-xs text-ink-muted">{s.description}</p></div>
                    <div className="flex shrink-0 gap-1.5">
                      <St s={PIPELINE_STATUS[s.key] ?? 'Planned'} />
                      {s.key === 'result_generation' ? null : <St s="Demo only" />}
                    </div>
                  </li>
                ))}
              </ol>
            )}
            <p className="text-xs">In <b>demo mode</b> stages 2–7 are simulated (no image is processed). In <b>real mode</b> with the active clinical-only baseline
              (<code>clinical_mu-0.1.0</code>), Stage 1 validates inputs, Stages 2–3 note that imaging voxels are skipped, Stage 4 encodes clinical features,
              and Stages 6–8 run calibrated inference, SHAP attributions, and report generation. When an imaging model is active without implemented voxel stages,
              the pipeline fails loudly with <code>STAGE_NOT_IMPLEMENTED</code>.</p>
          </Section>

          <Section id="models" title="Model architecture">
            <p>Models are built and evaluated one by one on patient-grouped splits:</p>
            <ul className="list-disc space-y-1 pl-5">
              <li><b>Model 1 — Clinical-only baseline (Calibrated LogisticRegression)</b> <St s="Implemented" /> — trained on <code>MU-Glioma-Post</code> (<code>n = 80</code> dev / <code>27</code> test): dev OOF ROC-AUC <b>0.775</b> (PR-AUC 0.783), held-out test ROC-AUC <b>0.597</b> (PR-AUC 0.643), external check on <code>RHUH-GBM</code> ROC-AUC 0.540. Remains the active default (<code>clinical_mu-0.1.0</code>) because it works without requiring a manual tumor mask upload.</li>
              <li><b>Model 2 — Clinical + Radiomics &amp; 3D Tumor Volumes</b> <St s="Implemented" /> — trained on both cohorts: (a) <code>MU-Glioma-Post</code> live-servable <code>SimpleITK</code> radiomics + 4-region volumes (<code>radiomics_mu-0.2.0</code>, <code>n = 106</code>, 228 features): dev OOF ROC-AUC <b>0.719</b> / PR-AUC <b>0.809</b>, held-out test ROC-AUC <b>0.563</b> / PR-AUC <b>0.724</b> (top SHAP: <code>clin_age</code>, <code>vol_ET_ml</code>, <code>rad_FLAIR_ET_voxel_count</code>); (b) <code>CFB-GBM</code> <code>t0</code> <code>PyRadiomics v3.1.0</code> (<code>radiomics_cfb-0.2.0</code>, <code>n = 181</code>): dev OOF ROC-AUC <b>0.663</b> / PR-AUC <b>0.771</b> vs clinical-only 0.434 / 0.570, held-out test ROC-AUC <b>0.591</b> / PR-AUC <b>0.769</b>.</li>
              <li><b>Model 3 — <code>3D ResNet-18</code> + 3D Grad-CAM</b> <St s="Implemented" /> — trained on <code>MU-Glioma-Post</code> <code>96³</code> tumor crops (<code>resnet3d_mu-0.3.0</code>, <code>64</code> dev train / <code>16</code> val / <code>26</code> test, 15 epochs): dev val ROC-AUC <code>0.429</code>, held-out test ROC-AUC <code>0.381</code> (PR-AUC <code>0.610</code>); confirms deep 3D CNNs trained from scratch overfit at small sample sizes, while <code>.pt</code> serving and 3D Grad-CAM NIfTI overlays work end-to-end.</li>
              <li><b>Model 4 — Longitudinal <code>Siamese 3D CNN</code></b> <St s="Implemented" /> — trained on <code>56</code> eligible longitudinal <code>MU-Glioma-Post</code> pairs (<code>Timepoint_1 &rarr; Timepoint_2</code>, <code>43</code> dev / <code>13</code> test, <code>siamese3d_mu-0.4.0</code>): dev val ROC-AUC <code>0.500</code>, held-out test ROC-AUC <code>0.500</code> (PR-AUC <code>0.782</code>); shows <code>34</code> dev training pairs are insufficient for deep longitudinal training from scratch.</li>
              <li><b>Model 5 — Multimodal Fusion (Late Stacker, Concat &amp; Gated)</b> <St s="Implemented" /> — fused Clinical + <code>SimpleITK</code> Radiomics + <code>ResNet3D18</code> embeddings on <code>MU-Glioma-Post</code> (<code>fusion_mu-0.5.0</code>, <code>n = 106</code>): <code>LateFusionStacker</code> dev OOF ROC-AUC <b>0.776</b> (test ROC-AUC <code>0.519</code>); <code>Multimodal Gated</code> test ROC-AUC <code>0.550</code> (PR-AUC <code>0.660</code>, F1 <code>0.769</code>).</li>
              <li><b>Model 6 — Penalized Cox PH Survival</b> <St s="Implemented" /> — evaluates right-censored progression-free survival from <code>T0</code> on <code>MU-Glioma-Post</code> (<code>survival_mu-0.1.0</code>, <code>n = 124</code>, <code>94</code> events): dev OOF <b>C-index 0.666</b>.</li>
            </ul>
            <p>Details: <code>MODEL_ARCHITECTURE.md</code>. Explainability: SHAP (clinical/radiomics) and Grad-CAM (MRI model).</p>
          </Section>

          <Section id="metrics" title="Evaluation metrics">
            <p>Reported on patient-level held-out data: accuracy, precision, recall/sensitivity, specificity, F1-score, ROC-AUC, PR-AUC, Brier score, calibration, and the C-index for survival models.
              Because recurrence cohorts are small and imbalanced, PR-AUC, calibration and confidence intervals matter as much as ROC-AUC. Model Insights renders the active model's <code>metrics.json</code> directly.</p>
          </Section>

          <Section id="limitations" title="Known limitations">
            <ul className="list-disc space-y-1 pl-5">
              <li>Model 1 (<code>clinical_mu-0.1.0</code>) uses clinical/molecular fields only; it drops from 0.775 dev OOF ROC-AUC to 0.597 on the held-out test split (and 0.540 on RHUH-GBM), showing that clinical data alone is not enough without MRI tumor burden.</li>
              <li>Public post-treatment cohorts are small, from few centers, and differ in protocols — expect limited generalisability.</li>
              <li>Pseudo-progression versus true recurrence can be hard to separate; label quality limits any model.</li>
              <li>Upload validation checks file structure only; orientation, registration and mask alignment are validated in the ML stages (planned).</li>
              <li>Overlay rendering in the viewer supports Grad-CAM and NIfTI masks; DICOM viewing is not yet supported.</li>
              <li>Explainability maps (SHAP, Grad-CAM) indicate model attention, not causal tumor biology.</li>
              <li>Single-user local prototype: no authentication, no audit trail, not suitable for identifiable patient data.</li>
            </ul>
          </Section>

          <Section id="status" title="Implementation status">
            <table className="w-full text-sm">
              <tbody className="divide-y divide-line">
                {([
                  ['REST API, SQLite storage, patient and scan management', 'Implemented'],
                  ['MRI upload with header validation (NIfTI, DICOM zip)', 'Implemented'],
                  ['Background pipeline with real, polled progress', 'Implemented'],
                  ['Frontend: prediction workflow, records, history, viewer, insights', 'Implemented'],
                  ['Dataset curation (MU-Glioma-Post NIfTI + clinical, CFB-GBM t0 radiomics, and RHUH-GBM)', 'Implemented'],
                  ['Models 1 & 2: Clinical-only (0.597 test) & SimpleITK/PyRadiomics (0.724 MU PR-AUC; 0.769 CFB PR-AUC)', 'Implemented'],
                  ['Pipeline stages 2–7 live NIfTI preprocessing/radiomics + SHAP/Grad-CAM runtime', 'Implemented'],
                  ['Models 3–6 live serving (ResNet3D, Siamese longitudinal, Fusion, Cox PH survival curve)', 'Implemented'],
                  ['DICOM→NIfTI conversion, patient clinical editing, prediction deletion, mask overlays', 'Implemented'],
                  ['Automated pretrained BraTS nnU-Net segmentation & 3D transfer learning', 'Planned'],
                  ['Prospective clinical evaluation and multi-center deployment', 'Future research'],
                ] as [string, Status][]).map(([t, s]) => <tr key={t}><td className="py-2 pr-4">{t}</td><td className="py-2 text-right"><St s={s} /></td></tr>)}
              </tbody>
            </table>
          </Section>
        </div>
      </div>
    </>
  )
}
