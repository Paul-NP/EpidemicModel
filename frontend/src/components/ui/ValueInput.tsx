import { useState, useRef, useEffect } from 'react';

interface ValueInputProps {
  value: string;
  onChange: (value: string) => void;
  coefficients: string[];
  placeholder?: string;
}

export function ValueInput({ value, onChange, coefficients, placeholder }: ValueInputProps) {
  const [showDropdown, setShowDropdown] = useState(false);
  const [filter, setFilter] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);
  const dropdownRef = useRef<HTMLDivElement>(null);

  const filteredCoefficients = coefficients.filter((c) =>
    c.toLowerCase().includes(filter.toLowerCase())
  );

  useEffect(() => {
    setFilter(value);
  }, [value]);

  const handleFocus = () => {
    setFilter(value);
    setShowDropdown(true);
  };

  const handleSelect = (selected: string) => {
    onChange(selected);
    setShowDropdown(false);
    inputRef.current?.focus();
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const newValue = e.target.value;
    onChange(newValue);
    setFilter(newValue);
    setShowDropdown(true);
  };

  const handleBlur = () => {
    setTimeout(() => setShowDropdown(false), 200);
  };

  return (
    <div className="relative">
      <input
        ref={inputRef}
        type="text"
        value={value}
        onChange={handleChange}
        onFocus={handleFocus}
        onBlur={handleBlur}
        placeholder={placeholder}
        className="w-full border border-gray-300 rounded px-2 py-1 text-sm"
      />

      {showDropdown && filteredCoefficients.length > 0 && (
        <div
          ref={dropdownRef}
          className="absolute z-50 mt-1 bg-white border border-gray-200 rounded shadow-lg max-h-40 overflow-y-auto min-w-[180px]"
        >
          {filteredCoefficients.map((coeff) => (
            <div
              key={coeff}
              className="px-3 py-1.5 text-sm hover:bg-blue-50 cursor-pointer text-gray-700"
              onClick={() => handleSelect(coeff)}
            >
              {coeff}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
