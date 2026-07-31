class ChatApp {
    constructor() {
        this.init();
    }

    init() {
        this.chatForm = document.getElementById('chat-form');
        this.chatInput = document.getElementById('chat-input');
        this.sendBtn = document.getElementById('send-btn');
        this.chatMessages = document.getElementById('chat-messages');
        this.modelProviderSelect = document.getElementById('model-provider');
        this.customSettingsGroup = document.getElementById('custom-settings-group');
        this.ollamaModelGroup = document.getElementById('ollama-model-group');
        this.clearChatBtn = document.getElementById('clear-chat');
        this.connectionStatus = document.getElementById('connection-status');

        // Initialize state
        this.isLoading = false;
        this.sessionId = Math.random().toString(36).substr(2, 9);

        // Set initial state based on dropdown
        this.updateSettingsVisibility();

        // Initialize slider values display
        this.updateSliderValueDisplay(document.getElementById('top-k'), 'top-k-value');
        this.updateSliderValueDisplay(document.getElementById('temperature'), 'temperature-value');

        // Event listeners
        this.chatForm.addEventListener('submit', (e) => this.handleSubmit(e));
        this.modelProviderSelect.addEventListener('change', () => this.updateSettingsVisibility());
        if (this.clearChatBtn) {
            this.clearChatBtn.addEventListener('click', () => this.clearChat());
        }

        // Slider event listeners for live value display
        document.getElementById('top-k').addEventListener('input', (e) => this.updateSliderValueDisplay(e.target, 'top-k-value'));
        document.getElementById('temperature').addEventListener('input', (e) => this.updateSliderValueDisplay(e.target, 'temperature-value'));

        // Handle Enter key in textarea (Shift+Enter for newline)
        this.chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.chatForm.dispatchEvent(new Event('submit'));
            }
        });

        // Auto-resize textarea
        this.chatInput.addEventListener('input', () => this.autoResizeTextarea());

        // Initial focus
        this.chatInput.focus();

        // Start connection health check
        this.checkConnection();
        setInterval(() => this.checkConnection(), 5000); // Check every 5 seconds
    }

    updateSliderValueDisplay(sliderElement, spanId) {
        const value = sliderElement.value;
        document.getElementById(spanId).textContent = value;
    }

    updateSettingsVisibility() {
        const provider = this.modelProviderSelect.value;
        if (provider === 'ollama') {
            this.customSettingsGroup.style.display = 'none';
            this.ollamaModelGroup.style.display = 'block';
        } else {
            this.customSettingsGroup.style.display = 'block';
            this.ollamaModelGroup.style.display = 'none';
        }
    }

    clearChat() {
        this.chatMessages.innerHTML = '';
        this.sessionId = Math.random().toString(36).substr(2, 9);
        this.chatInput.value = '';
        this.autoResizeTextarea();
        this.chatInput.focus();
    }

    autoResizeTextarea() {
        this.chatInput.style.height = 'auto';
        this.chatInput.style.height = (this.chatInput.scrollHeight) + 'px';
    }

    async handleSubmit(e) {
        e.preventDefault();

        const message = this.chatInput.value.trim();
        if (!message || this.isLoading) return;

        // Disable form and show loading state
        this.setLoading(true);
        this.addMessage('user', message);
        this.chatInput.value = '';
        this.chatInput.style.height = 'auto';

        try {
            // Get form data
            const formData = new FormData(this.chatForm);
            const data = Object.fromEntries(formData.entries());
            data.message = message;

            // Read sidebar values directly (they're outside the form)
            data.top_k = parseInt(document.getElementById('top-k').value) || 5;
            data.temperature = parseFloat(document.getElementById('temperature').value) || 0.7;

            // Determine backend type from dropdown
            data.backend = this.modelProviderSelect.value === 'ollama' ? 'ollama' : 'local';

            // Include Ollama settings if using Ollama backend
            if (data.backend === 'ollama') {
                data.ollama_host = 'http://localhost:11434';
                data.ollama_model = document.getElementById('ollama-model').value || 'llama3';
            }

            // Send request to backend
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(data)
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const result = await response.json();

            // Add bot response to chat
            this.addMessage('assistant', result.answer, result.sources, result.citation_verified);
        } catch (error) {
            console.error('Error:', error);
            this.addMessage('assistant', `Sorry, I encountered an error: ${error.message}`);
        } finally {
            this.setLoading(false);
            this.chatInput.focus();
        }
    }

    addMessage(sender, content, sources = [], citationVerified = false) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', sender);

        // Format content with markdown
        const formattedContent = this.markdownToHtml(content);

        messageDiv.innerHTML = `
            <div class="message-content">${formattedContent}</div>
            <div class="message-time">${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</div>
        `;

        // Add sources if available
        if (sources && sources.length > 0) {
            const sourcesButton = document.createElement('button');
            sourcesButton.className = 'sources-button';
            sourcesButton.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg> Sources`;
            sourcesButton.addEventListener('click', () => this.toggleSources(sourcesButton, sources));
            messageDiv.appendChild(sourcesButton);

            const sourcesPanel = document.createElement('div');
            sourcesPanel.className = 'sources-panel';
            sourcesPanel.innerHTML = `
                <h3>${citationVerified ? 'Cited sources' : 'Retrieved evidence'}</h3>
                ${sources.map((source, index) => `
                    <div class="source-item">
                        <h4>${this.escapeHtml(source.source || 'Document')}${source.page_number ? ` — Page ${source.page_number}` : ''} <span class="score">(${source.score?.toFixed(3) || 'N/A'})</span></h4>
                        <div class="sources-preview" onclick="this.nextElementSibling.classList.toggle('show')">Show context</div>
                        <p class="${source.source ? '' : 'hidden'}">${this.escapeHtml(source.content || source.snippet || 'No content available')}</p>
                        ${source.image_url ? `<a class="source-page-link" href="${source.image_url}" target="_blank" rel="noopener"><img class="source-page-image" src="${source.image_url}" alt="Source page from ${this.escapeHtml(source.source || 'document')}"></a>` : ''}
                    </div>
                `).join('')}
            `;
            messageDiv.appendChild(sourcesPanel);
        }

        this.chatMessages.appendChild(messageDiv);
        this.scrollToBottom();
    }

    toggleSources(button, sources) {
        const panel = button.parentElement.querySelector('.sources-panel');
        const isVisible = panel.style.display === 'block';
        panel.style.display = isVisible ? 'none' : 'block';
        button.textContent = isVisible ? 'Show sources' : 'Hide sources';
    }

    setLoading(isLoading) {
        this.isLoading = isLoading;
        this.sendBtn.disabled = isLoading;
        this.chatInput.disabled = isLoading;

        if (isLoading) {
            this.sendBtn.innerHTML = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="2" x2="12" y2="6"></line><line x1="12" y1="18" x2="12" y2="22"></line><line x1="4.93" y1="4.93" x2="7.76" y2="7.76"></line><line x1="16.24" y1="16.24" x2="19.07" y2="19.07"></line><line x1="2" y1="12" x2="6" y2="12"></line><line x1="18" y1="12" x2="22" y2="12"></line><line x1="4.93" y1="19.07" x2="7.76" y2="16.24"></line><line x1="16.24" y1="7.76" x2="19.07" y2="4.93"></line></svg>';
        } else {
            this.sendBtn.innerHTML = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>';
        }
    }

    scrollToBottom() {
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
    }

    scrollToTop() {
        this.chatMessages.scrollTop = 0;
    }

    // Simple markdown conversion for basic formatting
    markdownToHtml(text) {
        if (!text) return '';

        // Escape HTML first
        let escaped = text.replace(/[&<>"']/g, tag => ({
            '&': '&amp;',
            '<': '<',
            '>': '>',
            '"': '"',
            "'": '&#039;'
        }[tag]));

        // Handle line breaks
        escaped = escaped.replace(/\n/g, '<br>');

        // Handle inline code: `code`
        escaped = escaped.replace(/`([^`]+)`/g, '<code>$1</code>');

        // Handle bold **text**
        escaped = escaped.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

        // Handle italic *text*
        escaped = escaped.replace(/\*(.*?)\*/g, `<em>$1</em>`);

        // Handle links [text](url)
        escaped = escaped.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');

        return escaped;
    }

    escapeHtml(value) {
        return String(value).replace(/[&<>"']/g, tag => ({
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#039;'
        }[tag]));
    }

    // Check connection to backend
    async checkConnection() {
        try {
            const response = await fetch('/', { method: 'GET', timeout: 3000 });
            if (response.ok) {
                this.connectionStatus.textContent = '● Connected';
                this.connectionStatus.style.color = '#4caf50'; // green
            } else {
                this.connectionStatus.textContent = '● Disconnected';
                this.connectionStatus.style.color = '#f44336'; // red
            }
        } catch (error) {
            this.connectionStatus.textContent = '● Disconnected';
            this.connectionStatus.style.color = '#f44336'; // red
        }
    }
}

// Initialize the app when the DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.chatApp = new ChatApp();
});
