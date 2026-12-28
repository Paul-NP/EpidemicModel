import { Node, Edge } from 'reactflow';

// Данные React Flow узла для Stage узлов
export interface StageNodeData {
  label: string;         // Отображаемое имя (например, "S")
  startingNum: number | string;  // Может быть числом или строкой имени коэффициента
  isDirty?: boolean;
}

// Данные React Flow узла для Flow узлов
export interface FlowNodeData {
  weight: number | string;
  inducibility: boolean;
  outputShares: string[];  // Одно поле доли на каждый выходной порт
  outputPortCount: number;
  inducingStages: { stageName: string; coefficient: string }[];
  isDirty?: boolean;
}

export type ModelNode = Node<StageNodeData | FlowNodeData, 'stage' | 'flow'>;
export type ModelEdge = Edge;

// Расширенные данные ребра для индуцированности
export interface CustomEdgeData {
  isInducibility: boolean;
}
