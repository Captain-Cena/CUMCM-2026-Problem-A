"""Export recomputed numerical results without modifying submitted workbooks."""
from pathlib import Path
import argparse
import json
import math

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
RADII = [i / 10 for i in range(21)]
HEADER = ['时间\\到药材中心的距离', *RADII]


def numeric(value):
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), 4)


def sheet(wb, name, header, rows, final=False):
    ws = wb.create_sheet(name)
    ws.append(header)
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f'{name}: incorrect row length {len(row)}')
        ws.append(row)
    for cell in ws[1]:
        cell.font = Font(bold=True, color='233B50')
        cell.fill = PatternFill('solid', fgColor='E9EFF4')
        cell.alignment = Alignment(horizontal='center', wrap_text=True)
    ws.row_dimensions[1].height = 32
    ws.column_dimensions['A'].width = 28
    for j in range(2, len(header) + 1):
        ws.column_dimensions[get_column_letter(j)].width = 15
        if isinstance(header[j-1], (int, float)):
            ws.cell(1, j).number_format = '0.0'
    for row in ws.iter_rows(min_row=2):
        row[0].number_format = '0'
        for cell in row[1:]:
            cell.number_format = '0.0000'
    if final:
        ws.cell(ws.max_row, 1).number_format = '0.000000'
    ws.freeze_panes = 'B2'
    ws.sheet_view.showGridLines = False


def export(question, source, output):
    wb = Workbook()
    wb.remove(wb.active)
    if question in (1, 2):
        path = source / ('excel_data.json' if question == 1 else 'problem2_current/excel_data.json')
        data = json.loads(path.read_text(encoding='utf-8'))
        expected = 1800 if question == 1 else 10800
        for name in ('温度', '水分浓度'):
            if len(data[name]) != expected:
                raise ValueError(f'{path}: expected {expected} rows')
            sheet(wb, name, HEADER, ([r[0], *map(numeric, r[1:])] for r in data[name]))
    elif question == 3:
        with np.load(source / 'problem3/solution.npz') as z:
            sheet(wb, 'Sheet1', HEADER,
                  ([float(t), *map(numeric, c)] for t,c in zip(z['times'][1:],z['data'][1:,1])), final=True)
    else:
        with np.load(source / 'problem4/solution.npz') as z:
            sheet(wb, 'Sheet1', ['时间/s，距离/cm', *RADII, '药材表面'],
                  ([float(t), *map(numeric,c), numeric(s)] for t,c,s in zip(z['times'],z['data_abs'][:,1],z['surface'][:,1])), final=True)
    target = output / f'result{question}.xlsx'
    wb.save(target)
    print(f'Exported {target}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question', type=int, choices=range(1,5), action='append',
                        help='Export only the specified question; may be repeated.')
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'recomputed')
    args = parser.parse_args()
    if args.output_dir.resolve() == ROOT:
        parser.error('Use a separate output directory to protect the submitted result files.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for q in args.question or range(1,5):
        export(q, args.results_dir, args.output_dir)


if __name__ == '__main__':
    main()
