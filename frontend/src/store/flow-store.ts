import { create } from 'zustand';
import { Node, Edge, OnNodesChange, OnEdgesChange, OnConnect, OnSelectionChangeFunc, addEdge, applyNodeChanges, applyEdgeChanges } from 'reactflow';

interface FlowState {
  nodes: Node[];
  edges: Edge[];
  onNodesChange: OnNodesChange;
  onEdgesChange: OnEdgesChange;
  onConnect: OnConnect;
  onSelectionChange: OnSelectionChangeFunc;
  addNode: (type: 'stage' | 'flow', position: { x: number; y: number }) => void;
  removeNodes: (ids: string[]) => void;
  removeEdges: (ids: string[]) => void;
  updateNodeData: <D>(id: string, data: D) => void;
  updateNodePosition: (id: string, position: { x: number; y: number }) => void;
  setNodes: (nodes: Node[]) => void;
  setEdges: (edges: Edge[]) => void;
  copyNodes: () => Node[];
  copiedNodes: Node[] | null;
  pasteNodes: () => void;
  selectedNodeIds: string[];
  setSelectedNodeIds: (ids: string[]) => void;
}

export const useFlowStore = create<FlowState>()((set, get) => ({
  nodes: [],
  edges: [],
  selectedNodeIds: [],
  copiedNodes: null,

  onNodesChange: (changes) =>
    set((state) => ({
      nodes: applyNodeChanges(changes, state.nodes),
    })),

  onEdgesChange: (changes) =>
    set((state) => ({
      edges: applyEdgeChanges(changes, state.edges),
    })),

  onConnect: (connection) =>
    set((state) => ({
      edges: addEdge(connection, state.edges),
    })),

  onSelectionChange: ({ nodes: selectedNodes }) =>
    set({
      selectedNodeIds: selectedNodes.map((n) => n.id),
    }),

  addNode: (type, position) =>
    set((state) => {
      const id = type === 'stage' ? `stage_${Date.now()}` : `flow_${Date.now()}`;
      const newNode: Node = {
        id,
        type,
        position,
        data:
          type === 'stage'
            ? { label: 'Новая стадия', startingNum: 10 }
            : {
                weight: 0.5,
                inducibility: false,
                outputShares: ['1'],
                outputPortCount: 1,
                inducingStages: [],
              },
      };
      return { nodes: [...state.nodes, newNode] };
    }),

  removeNodes: (ids) =>
    set((state) => ({
      nodes: state.nodes.filter((n) => !ids.includes(n.id)),
      edges: state.edges.filter(
        (e) => !ids.includes(e.source) && !ids.includes(e.target)
      ),
    })),

  removeEdges: (ids) =>
    set((state) => ({
      edges: state.edges.filter((e) => !ids.includes(e.id)),
    })),

  updateNodeData: (id, data) =>
    set((state) => ({
      nodes: state.nodes.map((n) =>
        n.id === id ? { ...n, data: { ...n.data, ...data } } : n
      ),
    })),

  updateNodePosition: (id, position) =>
    set((state) => ({
      nodes: state.nodes.map((n) =>
        n.id === id ? { ...n, position } : n
      ),
    })),

  setNodes: (nodes) => set({ nodes }),
  setEdges: (edges) => set({ edges }),

  copyNodes: () => {
    const state = get();
    return state.nodes.filter((n) => state.selectedNodeIds.includes(n.id));
  },

  pasteNodes: () => {
    const state = get();
    if (!state.copiedNodes) return;
    const newNodes = state.copiedNodes.map((n) => ({
      ...n,
      id: `${n.type}_${Date.now()}_${Math.random()}`,
      position: { x: n.position.x + 50, y: n.position.y + 50 },
    }));
    set({ nodes: [...state.nodes, ...newNodes] });
  },

  setSelectedNodeIds: (ids) => set({ selectedNodeIds: ids }),
}));
