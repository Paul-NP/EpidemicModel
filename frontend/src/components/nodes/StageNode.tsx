import { memo, useCallback } from 'react';
import { Handle, Position, NodeProps } from 'reactflow';
import { StageNodeData } from '@/types/flow';
import { useFlowStore } from '@/store/flow-store';

export interface StageNodeProps extends Omit<NodeProps, 'data'> {
  data: StageNodeData;
}

const StageNode = memo(({ data, id, selected }: StageNodeProps) => {
  const updateNodeData = useFlowStore((s) => s.updateNodeData);

  const handleLabelChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      updateNodeData(id, { label: e.target.value });
    },
    [id, updateNodeData]
  );

  const handleNumChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      updateNodeData(id, { startingNum: e.target.value });
    },
    [id, updateNodeData]
  );

  return (
    <div
      className={`rounded-lg shadow-md overflow-hidden border-2 transition-all ${
        selected
          ? 'border-blue-500 ring-2 ring-blue-200'
          : 'border-blue-300'
      }`}
      style={{ width: 220 }}
    >
      {/* Шапка */}
      <div className="bg-blue-500 px-3 py-2">
        <input
          type="text"
          value={data.label}
          onChange={handleLabelChange}
          className="bg-transparent text-white font-semibold w-full outline-none text-sm"
          placeholder="Название стадии"
        />
      </div>

      {/* Тело */}
      <div className="bg-blue-50 px-3 py-3">
        <label className="text-xs text-gray-600 block mb-1">
          Стартовая численность
        </label>
        <input
          type="text"
          value={data.startingNum}
          onChange={handleNumChange}
          className="w-full border border-gray-300 rounded px-2 py-1 text-sm"
          placeholder="Число или имя коэффициента"
        />
      </div>

      {/* Порты */}
      {/* Верхний центр — красный (индуцированность) */}
      <Handle
        type="source"
        position={Position.Top}
        id="inducibility"
        style={{
          background: '#ef4444',
          top: 0,
          left: '50%',
          transform: 'translateX(-50%)',
        }}
        isConnectable={true}
      />

      {/* Левый центр — жёлтый (вход от потоков) */}
      <Handle
        type="target"
        position={Position.Left}
        id="input"
        style={{
          background: '#eab308',
          top: '50%',
        }}
        isConnectable={true}
      />

      {/* Правый центр — зелёный (выход к потокам) */}
      <Handle
        type="source"
        position={Position.Right}
        id="output"
        style={{
          background: '#22c55e',
          top: '50%',
        }}
        isConnectable={true}
      />
    </div>
  );
});

export default StageNode;
