import { useCallback, useMemo, useRef } from 'react';
import { ReactFlow, Controls, Background, Panel, EdgeChange } from 'reactflow';
import 'reactflow/dist/style.css';
import StageNode from '@/components/nodes/StageNode';
import FlowNode from '@/components/nodes/FlowNode';
import { DashedEdge } from '@/components/edges/DashedEdge';
import { CanvasToolbar } from './CanvasToolbar';
import { TabBar } from '../panels/TabBar';
import { ResultsChart } from '../charts/ResultsChart';
import { useFlowStore } from '@/store/flow-store';
import { useModelStore } from '@/store/model-store';
import { useUIStore } from '@/store/ui-store';

export function FlowCanvas() {
  const activeTab = useUIStore((s) => s.activeTab);
  const resultsData = useUIStore((s) => s.resultsData);
  const nodes = useFlowStore((s) => s.nodes);
  const edges = useFlowStore((s) => s.edges);
  const onNodesChange = useFlowStore((s) => s.onNodesChange);
  const onEdgesChange = useFlowStore((s) => s.onEdgesChange);
  const onConnect = useFlowStore((s) => s.onConnect);
  const onSelectionChange = useFlowStore((s) => s.onSelectionChange);
  const addNode = useFlowStore((s) => s.addNode);
  const setSelectedNodeIds = useFlowStore((s) => s.setSelectedNodeIds);
  const updateNodeData = useFlowStore((s) => s.updateNodeData);
  const markDirty = useModelStore((s) => s.markDirty);
  const timeUnit = useModelStore((s) => s.model.timeUnit);

  // Ref для валидации
  const nodesRef = useRef(nodes);
  nodesRef.current = nodes;

  const nodeTypes = useMemo(() => ({
    stage: StageNode,
    flow: FlowNode,
  }), []);

  const edgeTypes = useMemo(() => ({
    default: DashedEdge,
    inducibility: DashedEdge,
  }), []);

  // Валидация соединений — строгая проверка по цветам портов
  const validateConnection = useCallback(
    ({ source, target, sourceHandle, targetHandle }: any) => {
      if (!source || !target) return false;

      const sourceNode = nodesRef.current.find((n) => n.id === source);
      const targetNode = nodesRef.current.find((n) => n.id === target);

      if (!sourceNode || !targetNode) return false;

      // Stage порты: red (top, source), yellow (left, target), green (right, source)
      // Flow порты: red (top, target), green (left, target), yellow (right, source)

      let sourceColor: string | null = null;
      if (sourceNode.type === 'stage') {
        if (sourceHandle === 'inducibility') sourceColor = 'red';
        else if (sourceHandle === 'output') sourceColor = 'green';
        else sourceColor = 'yellow';
      } else {
        if (sourceHandle == null || sourceHandle === 'output') sourceColor = 'green';
        else if (sourceHandle?.startsWith('output')) sourceColor = 'yellow';
        else sourceColor = 'green';
      }

      let targetColor: string | null = null;
      if (targetNode.type === 'stage') {
        if (targetHandle === 'input') targetColor = 'yellow';
        else if (targetHandle === 'inducibility') targetColor = 'red';
        else targetColor = 'green';
      } else {
        if (targetHandle === 'input') targetColor = 'green';
        else if (targetHandle === 'inducibility') targetColor = 'red';
        else if (targetHandle?.startsWith('output')) targetColor = 'yellow';
        else targetColor = 'green';
      }

      if (sourceColor !== targetColor) return false;
      if (sourceNode.type === 'stage' && targetNode.type === 'stage') return false;
      if (sourceNode.type === 'flow' && targetNode.type === 'flow') return false;

      return true;
    },
    []
  );

  const onConnectHandler = useCallback(
    (connection: any) => {
      const isInducibility = connection.sourceHandle === 'inducibility';

      if (isInducibility && connection.source && connection.target) {
        const storeNodes = useFlowStore.getState().nodes;
        const sourceNode = storeNodes.find((n) => n.id === connection.source);
        const targetNode = storeNodes.find((n) => n.id === connection.target);

        if (sourceNode && targetNode && targetNode.type === 'flow') {
          const stageName = (sourceNode.data as any).label || 'Unknown';
          const flowData = targetNode.data as any;
          const currentStages = flowData.inducingStages || [];

          const exists = currentStages.some((s: any) => s.stageName === stageName);
          if (!exists) {
            updateNodeData(targetNode.id, {
              inducingStages: [
                ...currentStages,
                { stageName, coefficient: '1' },
              ],
            });
          }
        }
      }

      onConnect({
        ...connection,
        animated: true,
        style: { strokeDasharray: isInducibility ? '6 4' : 'none' },
      });
      markDirty();
    },
    [onConnect, markDirty, updateNodeData]
  );

  const onEdgesChangeHandler = useCallback(
    (changes: EdgeChange[]) => {
      // Проверяем, есть ли удаление edge — если это inducibility связь, удаляем из inducingStages
      const removeChanges = changes.filter((c) => c.type === 'remove');
      if (removeChanges.length > 0) {
        const store = useFlowStore.getState();
        const edgesToRemove = removeChanges.map((c) => store.edges.find((e) => e.id === c.id)).filter(Boolean);

        for (const edge of edgesToRemove) {
          if (edge && edge.sourceHandle === 'inducibility') {
            // Удаляем индуцирующую стадию из flow-узла
            const targetNode = store.nodes.find((n) => n.id === edge.target);
            if (targetNode && targetNode.type === 'flow') {
              const sourceNode = store.nodes.find((n) => n.id === edge.source);
              if (sourceNode) {
                const stageName = (sourceNode.data as any).label;
                const flowData = targetNode.data as any;
                const currentStages = (flowData.inducingStages || []).filter(
                  (s: any) => s.stageName !== stageName
                );
                updateNodeData(targetNode.id, { inducingStages: currentStages });
              }
            }
          }
        }
      }

      onEdgesChange(changes);
      markDirty();
    },
    [onEdgesChange, markDirty, updateNodeData]
  );

  const onNodesChangeHandler = useCallback(
    (changes: any[]) => {
      onNodesChange(changes);
      markDirty();
    },
    [onNodesChange, markDirty]
  );

  const onPaneClick = useCallback(() => {
    setSelectedNodeIds([]);
  }, [setSelectedNodeIds]);

  return (
    <div className="flex-1 flex flex-col overflow-hidden">
      <TabBar />
      <div className="flex-1 relative" style={{ minHeight: 0 }}>
        {activeTab === 'constructor' ? (
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChangeHandler}
            onEdgesChange={onEdgesChangeHandler}
            onConnect={onConnectHandler}
            onSelectionChange={onSelectionChange}
            onPaneClick={onPaneClick}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            isValidConnection={validateConnection}
            fitView
            minZoom={0.1}
            maxZoom={2}
            nodesDraggable
            nodesConnectable
            elementsSelectable
            panOnDrag
            zoomOnScroll
            zoomOnPinch
          >
            <Controls />
            <Background color="#e5e7eb" gap={16} />
            <Panel position="top-left">
              <CanvasToolbar
                onAddStage={() => addNode('stage', { x: 200, y: 100 })}
                onAddFlow={() => addNode('flow', { x: 200, y: 300 })}
              />
            </Panel>
          </ReactFlow>
        ) : (
          <div className="w-full h-full">
            <ResultsChart csvData={resultsData} timeUnit={timeUnit} />
          </div>
        )}
      </div>
    </div>
  );
}
