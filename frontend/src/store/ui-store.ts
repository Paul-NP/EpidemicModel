import { create } from 'zustand';

type Tab = 'constructor' | 'results';

interface UIState {
  activeTab: Tab;
  setActiveTab: (tab: Tab) => void;
  rightPanelOpen: boolean;
  setRightPanelOpen: (open: boolean) => void;
  contextMenu: { visible: boolean; x: number; y: number } | null;
  showContextMenu: (x: number, y: number) => void;
  hideContextMenu: () => void;
  resultsData: string | null;
  setResultsData: (data: string | null) => void;
  verificationResult: { passed: boolean; errors: string[] } | null;
  setVerificationResult: (result: { passed: boolean; errors: string[] } | null) => void;
}

export const useUIStore = create<UIState>()((set) => ({
  activeTab: 'constructor',
  setActiveTab: (tab) => set({ activeTab: tab }),
  rightPanelOpen: true,
  setRightPanelOpen: (open) => set({ rightPanelOpen: open }),

  contextMenu: null,
  showContextMenu: (x, y) => set({ contextMenu: { visible: true, x, y } }),
  hideContextMenu: () => set({ contextMenu: null }),

  resultsData: null,
  setResultsData: (data) => set({ resultsData: data }),

  verificationResult: null,
  setVerificationResult: (result) => set({ verificationResult: result }),
}));
