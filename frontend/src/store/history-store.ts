import { create } from 'zustand';
import { useFlowStore } from './flow-store';

interface HistoryState {
  past: string[];
  present: string;
  future: string[];
  canUndo: boolean;
  canRedo: boolean;
  push: (state: string) => void;
  undo: () => void;
  redo: () => void;
  clear: () => void;
  restoreFromPresent: () => void;
}

export const useHistoryStore = create<HistoryState>()((set, get) => ({
  past: [],
  present: '',
  future: [],
  canUndo: false,
  canRedo: false,

  push: (state) =>
    set((s) => ({
      past: s.past.length >= 50 ? s.past.slice(1) : [...s.past, s.present],
      present: state,
      future: [],
      canUndo: true,
      canRedo: false,
    })),

  undo: () =>
    set((s) => {
      if (s.past.length === 0) return s;
      const previous = s.past[s.past.length - 1];
      const newPast = s.past.slice(0, -1);
      return {
        past: newPast,
        present: previous,
        future: [s.present, ...s.future],
        canUndo: newPast.length > 0,
        canRedo: true,
      };
    }),

  redo: () =>
    set((s) => {
      if (s.future.length === 0) return s;
      const next = s.future[0];
      const newFuture = s.future.slice(1);
      return {
        past: [...s.past, s.present],
        present: next,
        future: newFuture,
        canUndo: true,
        canRedo: newFuture.length > 0,
      };
    }),

  clear: () =>
    set({
      past: [],
      present: '',
      future: [],
      canUndo: false,
      canRedo: false,
    }),

  restoreFromPresent: () => {
    const state = get().present;
    if (!state) return;
    try {
      const parsed = JSON.parse(state);
      if (parsed.nodes && parsed.edges) {
        useFlowStore.getState().setNodes(parsed.nodes);
        useFlowStore.getState().setEdges(parsed.edges);
      }
    } catch {
      // Ignore
    }
  },
}));
