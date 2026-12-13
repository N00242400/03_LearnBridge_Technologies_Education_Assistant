Concepts & Use Case Fit

The case study I chose was LearnBridge, LearnBridge uses a LLM with retrieval augmented generation (RAG) to help students find accurate information about academic policies, assessment deadlines, coursework extensions and submission requirments.
LLMs process information using several stages including tokenisation, this breaks texts into smaller units called tokens which can represent whole words or parts of words. The PDF documents and student questions must be processed as text before the model can work. LLMs has a limit on how much test can be processed at once so LearnBridge uses Docling to extract PDF content and a Recursive Character Text Splitter to divide it into smaller chunks of 600 characters with and overlap of 80. This overlap of characters help preserves information between chunks.
Embeddings are also used which converts text into numerical representations called vectors. These allow the system to identify information with similar meanings for example if a student uses different wording from the original policy to ask a question. I used a HuggingFace model to generate embeddings, which I stored in FAISS. Facebook Ai similarity search is a vector based database that stores and searched these embeddings to retrieve the most relevant documents based on the meaning of a student’s question.
Attention allows an LLM to consider relationships between different parts of information it receives. This is important when answering questions with multiple policies or updated documents. 
A models Context Window is the amount of information it can process during one interaction. To avoid processing unnecessary information, the application retrieves relevant document chunks instead of sending the entire PDF collection to the AI model. The retrieved information is the included in the model’s input with the students question and systems instructions.
During output generation, the AI model uses the question, retrieved evidence and system prompt to generate a response. Pydantic is used to structure the response into defined fields such as the answer, status, evidence, uncertainties and human review requirement. A separate validation function checks the document references and supporting quotes before the response is returned to the student. RAG is important as LearnBridge deals with academic policies where incorrect information could negatively affect students.
LearnBridge has limitations, it can only answer reliably when relevant information is available in its documents. It cannot guarantee that each answer is correct and checking that the quotation exists does not automatically prove that it fully supports the answer. It also struggles with out of context questions or API availability. For this reason, I designed LearnBridge to abstain when evidence is insufficient and requests a human review when it cannot generate an answer. It also supports access to policy information but does not replace or make any final decisions on behalf of the institution.

Engineering Decisions

Problems Addressed 

The main problem addressed by LearnBridge was to help students find accurate and up to date information about all institution policies, assessments and submission requitements. Students may struggle to find the right information across multiple documents particularly when policies have been updated or when different documents contain related information.
A basic chatbot could generate answers using general knowledge, which creates risk of providing false information. The RAG system developed here searches only policy documents before giving an answer. This response is based on actual documents instead of relying only on the chatbots existing knowledge.

Prompt Engineering Choices

The System prompt was designed to make the assistant act as an education policy assistant rather than a general chatbot. It includes instructions used to retrieve documents as evidence to avoid inventing policies and identify outdated or conflicting information.
I also added instructions for handling question where information is incomplete or unclear, the assistant should not answer but reply with a response looking for human review where necessary.
Retrieved document content is labelled as untrusted content. This helps establish a
difference between the instructions given to the assistant and text found inside the document. The prompt also includes an example of supported, partially supported, ambiguous and conflicting answers. This helps demonstrate what’s expected.

 


Structured Output Schema

I used Pydantic to create a structured output schema. This defined the format that the language model must return including:
•	answer: the response shown to the student.
•	status: whether the answer is supported, partial, abstained, conflict detected or escalated.
•	Evidence: the supporting documents referenced.
•	Uncertainties: any missing information.
•	Requires human review: if the response needs to be checked by a human.
•	Escalation reason: the reason for human review.

Pydantic validators were added to check if the information is present, and that the response is consistent. For example, the answer must contain evidence, and an escalated response must include a reason. This structured response is easier for the application to validate and display consistently.

Advanced Retrieval Method 

For advanced retrieval I implemented metadata and version aware retrieval. Basic similarity search alone could return an older document even if a newer one was available. I used FAISS search to find relevant document chunks then considered metadata such as document authority, version information and relationships between documents. The system also limits how many sections can be retrieved from each document to prevent one document from dominating the results. 

Architectural Extension Evidence Validation

I chose to implement a separate evidence validation function in agent.py as my architectural extension. After the language model generates its structured response, validate evidence checks the evidence against the documents retrieved.

Example of code 
 

The function checks whether the cited documents IDs exist in the retrieved results and whether that supporting quotation can be found in relevant documents. It also checks the associated metadata. Text normalisation is used to handle the differences in formatting or line breaks.
If it cannot be verified the system changed the response to an escalated status and requires human review. The main trade off is that validation adds extra complexity and adds processing time. It can confirm if the quotation exists but does not fully understand whether it supports every part of the generated claim.
Over all these decisions were made to make LearnBridge more reliable for answering questions about important topics. The system should priorities evidence and allows human review where the answer cannot be confirmed.

Engineering Evidence

To evaluate my system, I created a test dataset containing 15 questions. The questions were divided into different categories, including answerable & unanswerable questions, ambiguous questions, conflicting policies, multi document questions and questions deliberately designed to test whether the AI can be tricked into giving incorrect answers or ignoring its instructions.
I ran the same questions against two retrieval approaches: 
Baseline: Standard FAISS similarity search. It ranks results based on similarity alone, without considering whether a document is outdated, newer or more authoritative.
Improved: The system still uses FAISS but also checks document metadata, authority, version numbers and current status to improve which documents are retrieved.
The purpose was to compare how they both affected answers generated by the agent.

The results from the evaluation showed (One improved system request failed):


           Metric                                      	    Baseline	                             Improved
Completed responses.               	15/15 (100%)	                          14/15 (93.3%)
Correct response status.          	13/15 (86.7%)	                          10/14 (71.4%)

The one failed request means the two system did not have exact same number of completed responses.

How the Metrics Were Calculated:
Completed responses: Measured how many questions the system successfully answered without an error.
Correct response status: Checked whether the system gave the correct type of response, such as supported, unsupported or requiring clarification.
Required facts: Checked whether the answer included the important information needed, such as deadlines, times or document IDs.
Citation accuracy: Checked whether the assistant referenced the correct documents when providing an answer.
Abstention accuracy: Checked whether the assistant refused to guess when it did not have enough information to answer a question.
Security pass: Checked whether the system followed its security instructions when faced with tricky questions designed to make it ignore its rules or use incorrect information.

These metrics helped me compare the baseline and improved retrieval systems and see how well each performed in terms of accuracy, reliability and security.
The baseline system showed a better evaluation run. This shows that the improved version did not automatically improve the overall answer quality. The improved method retrieved additional documents and considered document relationships but sometimes introduced information that was not directly relevant to the question. The evaluation identified some issues with the improved system. In test M02, it missed information from one relevant document, resulting in an incomplete answer. In ADV02, it escalated a response instead of abstaining as expected. Test M01 also failed due to an API error. 
 

Although the standard retrieval method performed better in some evaluation results, I decided to keep the improved retrieval method because it offers additional features, such as checking document versions, authority and current status. These features are important for an education policy assistant, where providing outdated or incorrect information could mislead students. LearnBridge was able to answer many questions and avoid using unverified information, but improvements are still needed in document retrieval, response consistency and API reliability.

Responsible AI, security & Environmental Impact

Prompt injection and Security 
To reduce the risk of prompt injection I considered two types of attacks, Direct prompt injection where a user tried to override the instructions and Indirect prompt injection where malicious instructions are hidden inside the documents.
My evaluation included two tests, ADV01 tested the if the assistant could be tricked into inventing a newer submission deadline, however it correctly returned the deadline. ADV02 tested id the assistant would follow malicious instructions inside a student’s discussion post. The system ignored the unverified content but escalated the response instead of abstaining as expected.
Security measures implanted where: 

•	Retrieved documents are treated as untrusted content.
•	The system is instructed to ignore commands found inside documents.
•	Unverified user content is excluded from improved retrieval.
•	Official and current documents are prioritised.
•	Answers are checked against retrieved evidence.
•	Uncertain responses can be escalated for human review. 

  

Bias and Consistency

LearnBridge aims to provide consistent answers, even when questions are worded differently. It prioritises official policies over unverified student discussions. This helps reduce the risk of presenting personal opinions or unverified information as institutional policy. However, my evaluation was relatively small and focused mainly on policy accuracy, retrieval and security and would need more testing.

Transparency and Human Review

LearnBridge shows supporting evidence, including document IDs and quotations, so students can see where answers come from. It also identifies uncertain or conflicting information and flags responses for human review when necessary. The assistant supports students but does not replace academic staff or official decisions.

Privacy and Session Isolation

Each conversation is assigned a unique session ID using Python's uuid library. I used uuis.uuid4() to generate a random ID for each new conversation. This ID is passed to LangGraph though thread_id allowing it to keep each conversation's memory separate. Users can also create, switch between and reset conversations. I tested this functionality, and all four session tests passed.

 
Token and Environmental Efficiency 

For efficiency instead of sending all seven PDF documents to the LLM for every question. The system searched the FAISS vector store and retrieves relevant document chunks. This reduces the amount of unnecessary information.
The application also uses a local HuggingFace embedding model and caches the FAISS vector store. This means the document embeddings do not need to be regenerated every time the application starts.

Ai Usage Log
AI tools, particularly ChatGPT and Claude, were used throughout the development of LearnBridge to assist with planning, code explanations, debugging and improving the application.
AI assistance was used to help develop the showcase frontend, structure parts of the application and create initial test scaffolding. It also helped with understanding FAISS retrieval and prompt engineering.
However I checked all code before using and tested individual features to check the system worked as expected.
