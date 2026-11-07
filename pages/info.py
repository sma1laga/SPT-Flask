# pages/info.py
from flask import Blueprint, render_template, request
import json
from datetime import timezone, datetime

CONTACT_LOG_FILE = 'contact.log'
info_bp = Blueprint('info', __name__)

@info_bp.route('/bandpass_order')
def bandpass_order():
    # Renders the info page for bandpass order details.
    return render_template('bandpass_order.html')

@info_bp.route('/sampling')
def sampling():
    # Renders the info page for sampling details.
    return render_template('info_sampling.html')

@info_bp.route('/polezero')
def polezero():
    # This template displays the LaTeX document for pole–zero information (embedded as a PDF).
    return render_template('info_polezero.html')

@info_bp.route('/noise_reduction')
def noise_reduction():
    # Render an HTML template that embeds your LaTeX PDF or displays the theoretical explanation.
    return render_template('info_noise_reduction.html')

@info_bp.route('/about')
def about():
    return render_template('about.html')  # Create about.html template


@info_bp.route('/hall-of-fame')
def hall_of_fame():
    """community members who contributed"""
    return render_template('hall_of_fame.html')

@info_bp.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        message = request.form.get('message', '').strip()
        if '@' not in email:
            error = 'Please enter a valid email address.'
            return render_template('contact.html', error=error, name=name,
                                   email=email, message=message)
        data = {
            'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'name': name,
            'email': email,
            'message': message,
        }
        try:
            with open(CONTACT_LOG_FILE, 'a') as f:
                f.write(json.dumps(data) + '\n')
        except Exception:
            pass
        success = 'Thank you for your report!'
        return render_template('contact.html', success=success)
    return render_template('contact.html')


@info_bp.route('/impressum')
def impressum():
    return render_template('impressum.html')


@info_bp.route('/privacy')
def privacy():
    return render_template('privacy_policy.html')


@info_bp.route('/news')
def news():
    releases = [
        # Default template with: version / codename / date / whats the acctual update (highlights)
         {
             "version": "1.5.1",
             "codename": "Winter Edition",
             "date": "November 7, 2026",
             "highlights": [
                 "Winter look for the top bar: night sky, snow and a passing sleigh, with a small pause switch in the corner",
                 "Every demo in the library now has its own icon",
                 "Icons are back across the site: Font Awesome had stopped loading",
                 "The active page and hover effects are visible again in the dark mode navigation",
             ],
         },
         { 
             "version": "1.2.1",
             "codename": "Statistical Signal Processing Demos",
             "date": "February 2, 2026",
             "highlights": [
                 "11 new modules on Statistical Signal Processing separated in Probability Calculus and Random Variables & Stochastic Processes",
             ],
         },

    ]
    return render_template('news.html', releases=releases)