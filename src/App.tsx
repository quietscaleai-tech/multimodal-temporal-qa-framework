/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState } from 'react';
import sampleDataset from '../data/sample_annotations.json';
import { type ClipPayload } from './qaEngine';
import { ValidatorView } from './components/ValidatorView';
import { SamplerView } from './components/SamplerView';
import { PlaybookView } from './components/PlaybookView';

type ActiveTab = 'validator' | 'sampler' | 'playbook';

const INITIAL_CLIPS = sampleDataset.clips as ClipPayload[];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('validator');
  const [clips, setClips] = useState<ClipPayload[]>(INITIAL_CLIPS);

  const handleUpdateClip = (clipId: string, updated: ClipPayload) => {
    setClips((prev) =>
      prev.map((c) => (c.clip_id === clipId ? updated : c))
    );
  };

  const handleResetAll = () => {
    setClips(INITIAL_CLIPS);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Bar Contract: Brand wordmark — Concise nav tabs — 1 Primary CTA */}
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 md:py-0 md:h-16 flex flex-wrap md:flex-nowrap items-center justify-between gap-x-8 gap-y-2">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('validator');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Temporal QA Framework
          </a>

          <nav
            aria-label="Primary sections"
            className="order-3 md:order-none w-full md:w-auto flex items-center gap-6 text-sm font-medium overflow-x-auto"
          >
            <button
              type="button"
              onClick={() => setActiveTab('validator')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'validator'
                  ? 'border-blue-700 text-slate-900'
                  : 'border-transparent text-slate-600 hover:text-slate-900'
              }`}
            >
              Validator
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('sampler')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'sampler'
                  ? 'border-blue-700 text-slate-900'
                  : 'border-transparent text-slate-600 hover:text-slate-900'
              }`}
            >
              Batch Sampler
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('playbook')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'playbook'
                  ? 'border-blue-700 text-slate-900'
                  : 'border-transparent text-slate-600 hover:text-slate-900'
              }`}
            >
              Playbook &amp; Rework
            </button>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => {
                handleResetAll();
                setActiveTab('validator');
              }}
              className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Reset Batch
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        <div className="mb-6">
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Multimodal Video Annotation Quality Assurance
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Dataset: {sampleDataset.dataset_name} · Rubric{' '}
            {sampleDataset.rubric_version} · CLI modules:
            src/temporal_qa_validator.py &amp; src/risk_stratified_sampler.py
          </p>
        </div>

        {activeTab === 'validator' && (
          <ValidatorView
            clips={clips}
            onResetAll={handleResetAll}
            onUpdateClip={handleUpdateClip}
          />
        )}
        {activeTab === 'sampler' && <SamplerView clips={clips} />}
        {activeTab === 'playbook' && <PlaybookView />}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>multimodal-temporal-qa-framework · Rubric v2.4.0</span>
          <span className="font-mono">
            python3 -m unittest discover -s tests -v
          </span>
        </div>
      </footer>
    </div>
  );
}
