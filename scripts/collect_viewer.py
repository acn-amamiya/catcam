"""
collect_viewer.py - Web UI for reviewing, moving, and deleting collected images

Single UI to handle the full image curation workflow:
  - View images in any category (unknown / cat1 / cat2 / other / unsure)
  - Multi-select with checkboxes
  - Bulk operations: delete or move to another category
  - Each card shows the preview (480x360) and the training crop (224x224)
    side by side so the actual training data quality is visible

Directory layout (managed by this app):
  dataset/{category}/X.jpg           Training images (224x224)
  dataset/_preview/{category}/X.jpg  Preview images (480x360)

Moves and deletes always affect both the training and preview versions to keep
them paired, regardless of which category they live in.

Access:
  http://raspberrypi.local:5002
"""

import os
import shutil
from flask import Flask, render_template, request, jsonify, send_from_directory

# ============================================================
# Settings
# ============================================================
BASE_DIR     = '/home/pi/cat_project'
DATASET_DIR  = os.path.join(BASE_DIR, 'dataset')
PREVIEW_ROOT = os.path.join(DATASET_DIR, '_preview')
LOG_FILE     = os.path.join(BASE_DIR, 'logs/collect.log')
PORT         = 5002
CAMERA_PORT  = 8000

CATEGORIES = ['unknown', 'cat1', 'cat2', 'other', 'unsure']
CAT_LABELS = {
    'unknown': '未分類',
    'cat1':    'サビ猫',
    'cat2':    'ブルートータス',
    'other':   '猫以外',
    'unsure':  '要確認',
}

# ============================================================
# Flask
# ============================================================
app = Flask(__name__)


# ============================================================
# Helpers
# ============================================================
def train_dir(category):
    return os.path.join(DATASET_DIR, category)

def preview_dir(category):
    return os.path.join(PREVIEW_ROOT, category)

def ensure_category_dirs(category):
    os.makedirs(train_dir(category),   exist_ok=True)
    os.makedirs(preview_dir(category), exist_ok=True)

def list_files(category):
    """Return list of items in a category: [{name, has_train, has_preview}, ...]"""
    td = train_dir(category)
    pd = preview_dir(category)
    train_files   = set(f for f in os.listdir(td) if f.lower().endswith('.jpg')) if os.path.exists(td) else set()
    preview_files = set(f for f in os.listdir(pd) if f.lower().endswith('.jpg')) if os.path.exists(pd) else set()
    all_names = sorted(train_files | preview_files, reverse=True)
    return [
        {
            'name':        name,
            'has_train':   name in train_files,
            'has_preview': name in preview_files,
        }
        for name in all_names
    ]

def category_counts():
    counts = {}
    for cat in CATEGORIES:
        ensure_category_dirs(cat)
        td = train_dir(cat)
        pd = preview_dir(cat)
        names = set()
        if os.path.exists(td):
            names |= set(f for f in os.listdir(td) if f.lower().endswith('.jpg'))
        if os.path.exists(pd):
            names |= set(f for f in os.listdir(pd) if f.lower().endswith('.jpg'))
        counts[cat] = len(names)
    return counts

def parse_save_reasons():
    """Parse collect.log to map filename -> reason (motion/periodic). Used for unknown filter."""
    reasons = {}
    if not os.path.exists(LOG_FILE):
        return reasons
    try:
        with open(LOG_FILE, 'r') as f:
            for line in f:
                if 'Saved [' not in line:
                    continue
                try:
                    bracket_start = line.index('Saved [') + len('Saved [')
                    bracket_end   = line.index(']:', bracket_start)
                    reason = line[bracket_start:bracket_end]
                    rest = line[bracket_end+2:].strip()
                    fname = os.path.basename(rest.split()[0])
                    if fname.endswith('.jpg'):
                        reasons[fname] = reason
                except (ValueError, IndexError):
                    continue
    except IOError:
        pass
    return reasons

def safe_filename(name):
    """Return True if name is a safe single filename (no path traversal)."""
    return (
        bool(name) and
        '/' not in name and '\\' not in name and
        name.endswith('.jpg') and
        '..' not in name
    )

# ============================================================
# Routes
# ============================================================
@app.route('/')
def index():
    current_cat = request.args.get('cat', 'unknown')
    if current_cat not in CATEGORIES:
        current_cat = 'unknown'

    filter_type = request.args.get('filter', 'all')
    if filter_type not in ('all', 'motion', 'periodic'):
        filter_type = 'all'

    ensure_category_dirs(current_cat)
    items = list_files(current_cat)

    # Filter by save reason (only meaningful for 'unknown' since log records
    # save events when the image first lands there)
    if filter_type != 'all':
        reasons = parse_save_reasons()
        items = [it for it in items if reasons.get(it['name']) == filter_type]

    host = request.host.split(':')[0]
    camera_url = f'http://{host}:{CAMERA_PORT}/'

    return render_template('viewer.html',
        categories=CATEGORIES,
        labels=CAT_LABELS,
        current_cat=current_cat,
        filter_type=filter_type,
        items=items,
        counts=category_counts(),
        camera_url=camera_url,
    )

@app.route('/train/<category>/<filename>')
def serve_train(category, filename):
    if category not in CATEGORIES:
        return 'Not found', 404
    return send_from_directory(train_dir(category), filename)

@app.route('/preview/<category>/<filename>')
def serve_preview(category, filename):
    if category not in CATEGORIES:
        return 'Not found', 404
    return send_from_directory(preview_dir(category), filename)

@app.route('/bulk-delete', methods=['POST'])
def bulk_delete():
    data      = request.get_json()
    category  = data.get('category', '')
    filenames = data.get('filenames', [])

    if category not in CATEGORIES:
        return jsonify({'ok': False, 'error': 'invalid category'})

    if not isinstance(filenames, list):
        return jsonify({'ok': False, 'error': 'filenames must be a list'})

    deleted = 0
    for name in filenames:
        if not safe_filename(name):
            continue
        for d in (train_dir(category), preview_dir(category)):
            path = os.path.join(d, name)
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        deleted += 1

    return jsonify({'ok': True, 'deleted': deleted})

@app.route('/bulk-move', methods=['POST'])
def bulk_move():
    data      = request.get_json()
    from_cat  = data.get('from', '')
    to_cat    = data.get('to', '')
    filenames = data.get('filenames', [])

    if from_cat not in CATEGORIES or to_cat not in CATEGORIES:
        return jsonify({'ok': False, 'error': 'invalid category'})
    if from_cat == to_cat:
        return jsonify({'ok': False, 'error': 'from and to are the same'})
    if not isinstance(filenames, list):
        return jsonify({'ok': False, 'error': 'filenames must be a list'})

    ensure_category_dirs(to_cat)

    moved = 0
    for name in filenames:
        if not safe_filename(name):
            continue

        # Move train file
        src_train = os.path.join(train_dir(from_cat), name)
        dst_train = os.path.join(train_dir(to_cat),   name)
        if os.path.exists(src_train):
            try:
                shutil.move(src_train, dst_train)
            except OSError:
                continue

        # Move preview file (if exists)
        src_prev = os.path.join(preview_dir(from_cat), name)
        dst_prev = os.path.join(preview_dir(to_cat),   name)
        if os.path.exists(src_prev):
            try:
                shutil.move(src_prev, dst_prev)
            except OSError:
                pass

        moved += 1

    return jsonify({'ok': True, 'moved': moved})

# ============================================================
# Entry point
# ============================================================
if __name__ == '__main__':
    for cat in CATEGORIES:
        ensure_category_dirs(cat)
    app.run(host='0.0.0.0', port=PORT, threaded=True)
