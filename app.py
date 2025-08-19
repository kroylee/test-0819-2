# app.py
from flask import Flask, request, jsonify, send_from_directory
from model import fit_ols_from_strings

app = Flask(__name__, static_folder='.')

@app.route('/')
def index():
    # serve front.html from current dir
    return send_from_directory('.', 'front.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = None
    if request.is_json:
        data = request.get_json()
    else:
        data = request.form or request.values
    x_str = data.get('x', '') if data else ''
    y_str = data.get('y', '') if data else ''
    try:
        intercept, slope, r2, mse = fit_ols_from_strings(x_str, y_str)
        return jsonify({
            'intercept': intercept,
            'slope': slope,
            'r2': r2,
            'mse': mse
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # for learning/demo only: listen on all interfaces.
    app.run(host='0.0.0.0', port=80)
