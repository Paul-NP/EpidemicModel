import { Model, Stage, Flow, Factor } from '@/types/model';
import { ModelNode, StageNodeData, FlowNodeData } from '@/types/flow';
import { generateStageId, generateFlowId } from './node-utils';
import { Node, Edge } from 'reactflow';

// Полное состояние проекта для сохранения/загрузки
export interface ProjectData {
  version: string;
  model: Model;
  nodes: Node<StageNodeData | FlowNodeData, 'stage' | 'flow'>[];
  edges: Edge[];
}

// Преобразование React Flow узлов/рёбер в домашнюю модель
export function flowToModel(nodes: ModelNode[], edges: any[], factors: Factor[] = []): Model {
  const stages: Stage[] = [];
  const flows: Flow[] = [];

  for (const node of nodes) {
    if (node.type === 'stage') {
      const data = node.data as StageNodeData;
      stages.push({
        name: data.label,
        num: Number(data.startingNum) || 0,
      });
    } else if (node.type === 'flow') {
      const data = node.data as FlowNodeData;

      // 1. start — стадия, от которой идёт зелёная связь (output port → flow input port)
      // На FlowNode зелёный порт — target слева, значит ищем edges где flow — target
      const incomingEdges = edges.filter(
        (e: any) => e.target === node.id && e.targetHandle === 'input'
      );
      let startStageName = '';
      for (const e of incomingEdges) {
        const sourceNode = nodes.find((n) => n.id === e.source);
        if (sourceNode && sourceNode.type === 'stage') {
          startStageName = (sourceNode.data as StageNodeData).label;
          break;
        }
      }

      // 2. end — стадии-цели от жёлтых выходных портов потока, значения = outputShares
      // На FlowNode жёлтые порты — source справа, значит ищем edges где flow — source
      const outputEdges = edges.filter(
        (e: any) => e.source === node.id && e.sourceHandle?.startsWith('output')
      );
      const end: Record<string, string> = {};
      for (const e of outputEdges) {
        const targetNode = nodes.find((n) => n.id === e.target);
        if (targetNode && targetNode.type === 'stage' && e.sourceHandle) {
          const stageName = (targetNode.data as StageNodeData).label;
          const portIndex = parseInt(e.sourceHandle.replace('output-', ''));
          const share = (data.outputShares || ['1'])[portIndex] || '1';
          end[stageName] = share;
        }
      }

      // 3. inducing — индуцирующие стадии (красные порты), значения = inducingStages
      const inducing: Record<string, string> = {};
      const inducingStages = data.inducingStages || [];
      for (const ind of inducingStages) {
        inducing[ind.stageName] = ind.coefficient || '1';
      }

      flows.push({
        start: startStageName,
        factor: String(data.weight),
        end,
        inducing,
      });
    }
  }

  return {
    name: 'Модель',
    stages,
    factors,
    flows,
    duration: 100,
  };
}

// Преобразование домашней модели в React Flow узлы
export function modelToFlow(model: Model): { nodes: ModelNode[]; edges: any[] } {
  const nodes: ModelNode[] = [];
  const edges: any[] = [];

  let stageIndex = 0;
  let flowIndex = 0;

  // Создаём узлы стадий
  for (const stage of model.stages) {
    nodes.push({
      id: generateStageId(),
      type: 'stage',
      position: {
        x: 100 + (stageIndex % 3) * 300,
        y: 100 + Math.floor(stageIndex / 3) * 200,
      },
      data: {
        label: stage.name,
        startingNum: stage.num,
      },
    });
    stageIndex++;
  }

  // Создаём узлы потоков
  for (const flow of model.flows) {
    const endKeys = Object.keys(flow.end || {});
    const inducingEntries = Object.entries(flow.inducing || {});

    nodes.push({
      id: generateFlowId(),
      type: 'flow',
      position: {
        x: 100 + (flowIndex % 3) * 300,
        y: 400 + Math.floor(flowIndex / 3) * 250,
      },
      data: {
        weight: flow.factor,
        inducibility: inducingEntries.length > 0,
        outputShares: endKeys.length > 0 ? endKeys.map(() => '1') : ['1'],
        outputPortCount: endKeys.length || 1,
        inducingStages: inducingEntries.map(([stageName, coefficient]) => ({
          stageName,
          coefficient: String(coefficient),
        })),
      },
    });
    flowIndex++;
  }

  return { nodes, edges };
}

// Сохранение полного проекта (nodes + edges + model metadata)
export function saveProject(
  nodes: Node[],
  edges: Edge[],
  modelName: string,
  modelDuration: number,
  modelDescription: string,
  modelTimeUnit: string | undefined,
  modelFactors: Factor[]
): ProjectData {
  const stageNodes = nodes.filter(
    (n): n is Node<StageNodeData, 'stage'> => n.type === 'stage'
  );
  const flowNodes = nodes.filter(
    (n): n is Node<FlowNodeData, 'flow'> => n.type === 'flow'
  );

  return {
    version: '1.0',
    model: {
      name: modelName,
      description: modelDescription,
      duration: modelDuration,
      timeUnit: modelTimeUnit,
      stages: stageNodes.map((n) => ({
        name: n.data.label,
        num: Number(n.data.startingNum) || 0,
      })),
      factors: modelFactors,
      flows: flowNodes.map((flowNode) => {
        const data = flowNode.data as FlowNodeData;

        // start: стадия, от которой идёт зелёная связь К этому потоку
        // На FlowNode зелёный порт — target слева (id='input')
        const incomingEdges = edges.filter(
          (e: any) => e.target === flowNode.id && e.targetHandle === 'input'
        );
        let startStageName = '';
        for (const e of incomingEdges) {
          const sourceNode = nodes.find((sn) => sn.id === e.source);
          if (sourceNode && sourceNode.type === 'stage') {
            startStageName = (sourceNode.data as StageNodeData).label;
            break;
          }
        }

        // end: стадии-цели от жёлтых выходных портов
        // На FlowNode жёлтые порты — source справа (id='output-N')
        const outputEdges = edges.filter(
          (e: any) =>
            e.source === flowNode.id && e.sourceHandle && e.sourceHandle.startsWith('output')
        );
        const end: Record<string, string> = {};
        for (const e of outputEdges) {
          const targetNode = nodes.find((tn) => tn.id === e.target);
          if (targetNode && targetNode.type === 'stage' && e.sourceHandle) {
            const portIndex = parseInt(e.sourceHandle.replace('output-', ''));
            end[(targetNode.data as StageNodeData).label] =
              (data.outputShares || ['1'])[portIndex] || '1';
          }
        }

        // inducing: индуцирующие стадии (красные порты)
        const inducing: Record<string, string> = {};
        for (const ind of data.inducingStages || []) {
          inducing[ind.stageName] = ind.coefficient || '1';
        }

        return {
          start: startStageName,
          factor: String(data.weight),
          end,
          inducing,
        };
      }),
    },
    nodes: nodes as Node<StageNodeData | FlowNodeData, 'stage' | 'flow'>[],
    edges,
  };
}

// Загрузка проекта из JSON
export function loadProject(json: string): ProjectData | null {
  try {
    const data = JSON.parse(json) as ProjectData;
    if (!data.nodes || !data.edges) return null;
    return data;
  } catch {
    return null;
  }
}
